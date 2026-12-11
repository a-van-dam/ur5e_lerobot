"""
Shared Linux V4L2 camera discovery, default-index resolution, software focus control,
and OpenCV capture helpers.

Ensures GUI tools and test scripts automatically adapt when moving between computers
where connected USB cameras receive different /dev/videoN indices (e.g. /dev/video0 and
/dev/video2 instead of /dev/video4 and /dev/video6), configures V4L2 + MJPG so
MJPG-only and dual USB cameras open reliably, and supports per-camera V4L2 focus
detection and manual/autofocus control.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import cv2
except ImportError:
    cv2 = None


# Linux V4L2 ioctl constants
_VIDIOC_QUERYCAP = 0x80685600
_VIDIOC_QUERYCTRL = 0xC0445624
_VIDIOC_G_CTRL = 0xC008561B
_VIDIOC_S_CTRL = 0xC008561C

_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_DEVICE_CAPS = 0x80000000

_V4L2_CID_FOCUS_ABSOLUTE = 0x009A090A
_V4L2_CID_FOCUS_AUTO = 0x009A090C
_V4L2_CTRL_FLAG_DISABLED = 0x0001

REPO_ROOT = Path(__file__).resolve().parent.parent
FOCUS_CONFIG_PATH = REPO_ROOT / "config" / "camera_focus_config.json"


def is_v4l2_capture_device(dev_path: str) -> Optional[bool]:
    """
    Returns True if dev_path supports V4L2 video capture, False if it is a metadata/non-capture
    node, or None if the ioctl query cannot be performed (non-Linux or permission error).
    """
    if fcntl is None or not sys.platform.startswith("linux"):
        return None

    fd = -1
    try:
        try:
            fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
        except PermissionError:
            fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
        buf = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf)
        caps, dev_caps = struct.unpack_from("<II", buf, 84)
        effective_caps = dev_caps if (caps & _V4L2_CAP_DEVICE_CAPS) else caps
        return bool(effective_caps & _V4L2_CAP_VIDEO_CAPTURE)
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def get_camera_device_key(camera_id: int) -> str:
    """Returns a stable human-readable camera identifier for persisting focus settings."""
    name_file = Path(f"/sys/class/video4linux/video{camera_id}/name")
    if name_file.exists():
        try:
            raw = name_file.read_text().strip()
            clean = raw.split(":")[0].strip()
            if clean:
                return clean
        except Exception:
            pass
    return f"video{camera_id}"


def detect_available_cameras() -> List[Tuple[int, str]]:
    """
    Scans Linux v4l2 device nodes and returns a list of (camera_index, user_friendly_label).
    Filters out metadata-only sub-nodes using V4L2 VIDIOC_QUERYCAP (with sysfs 'index' fallback).
    """
    cameras: List[Tuple[int, str]] = []
    v4l_dir = Path("/sys/class/video4linux")
    if v4l_dir.exists():
        devs = sorted(
            v4l_dir.glob("video*"),
            key=lambda p: int(p.name.replace("video", "")) if p.name.replace("video", "").isdigit() else 999,
        )
        for dev in devs:
            suffix = dev.name.replace("video", "")
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            dev_path = f"/dev/video{idx}"

            cap_ok = is_v4l2_capture_device(dev_path)
            if cap_ok is False:
                continue
            if cap_ok is None:
                idx_file = dev / "index"
                if idx_file.exists():
                    try:
                        if idx_file.read_text().strip() != "0":
                            continue
                    except Exception:
                        pass

            name_file = dev / "name"
            dev_name = name_file.read_text().strip() if name_file.exists() else f"Camera {idx}"
            clean_name = dev_name.split(":")[0].strip() or f"Camera {idx}"
            cameras.append((idx, f"/dev/video{idx}: {clean_name}"))

    if not cameras:
        cameras = [(0, "/dev/video0: Default Camera")]
    return cameras


def resolve_camera_indices(
    available_cameras: List[Tuple[int, str]],
    requested_cam1: Optional[int] = None,
    requested_cam2: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Resolves primary and secondary camera indices against actually connected devices.

    - If requested_cam1 exists in available_cameras, keeps it; otherwise picks the first detected camera.
    - If requested_cam2 exists in available_cameras and differs from cam1, keeps it; otherwise picks
      the first detected camera different from cam1.
    """
    avail_ids = [idx for idx, _ in available_cameras]
    if not avail_ids:
        cam1 = requested_cam1 if requested_cam1 is not None else 0
        cam2 = requested_cam2 if (requested_cam2 is not None and requested_cam2 != cam1) else (cam1 + 2)
        return cam1, cam2

    if requested_cam1 is not None and requested_cam1 in avail_ids:
        cam1 = requested_cam1
    else:
        cam1 = avail_ids[0]

    other_ids = [idx for idx in avail_ids if idx != cam1]
    if requested_cam2 is not None and requested_cam2 in other_ids:
        cam2 = requested_cam2
    elif other_ids:
        cam2 = other_ids[0]
    elif requested_cam2 is not None:
        cam2 = requested_cam2
    else:
        cam2 = cam1

    return cam1, cam2


# =============================================================================
# Software Focus Detection, Control & Persistence (V4L2)
# =============================================================================

def _v4l2_query_ctrl(fd: int, ctrl_id: int) -> Optional[Dict[str, Any]]:
    qbuf = bytearray(68)
    struct.pack_into("<I", qbuf, 0, ctrl_id)
    try:
        fcntl.ioctl(fd, _VIDIOC_QUERYCTRL, qbuf)
    except OSError:
        return None
    rid, rtype = struct.unpack_from("<II", qbuf, 0)
    cname = qbuf[8:40].split(b"\x00")[0].decode(errors="replace")
    rmin, rmax, rstep, rdef, rflags = struct.unpack_from("<iiiiI", qbuf, 40)
    if rflags & _V4L2_CTRL_FLAG_DISABLED:
        return None
    return {
        "id": rid,
        "type": rtype,
        "name": cname,
        "min": rmin,
        "max": rmax,
        "step": max(1, rstep),
        "default": rdef,
        "flags": rflags,
    }


def _v4l2_get_ctrl(fd: int, ctrl_id: int) -> Optional[int]:
    cbuf = bytearray(8)
    struct.pack_into("<Ii", cbuf, 0, ctrl_id, 0)
    try:
        fcntl.ioctl(fd, _VIDIOC_G_CTRL, cbuf)
        return int(struct.unpack_from("<i", cbuf, 4)[0])
    except OSError:
        return None


def _v4l2_set_ctrl(fd: int, ctrl_id: int, value: int) -> bool:
    cbuf = bytearray(8)
    struct.pack_into("<Ii", cbuf, 0, ctrl_id, int(value))
    try:
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, cbuf)
        return True
    except OSError:
        return False


def snap_focus_value(value: int, min_val: int, max_val: int, step: int) -> int:
    """Clamps and aligns a focus value to the camera's hardware min/max/step."""
    step = max(1, int(step))
    clamped = max(int(min_val), min(int(max_val), int(round(value))))
    snapped = int(min_val) + int(round((clamped - int(min_val)) / step)) * step
    return max(int(min_val), min(int(max_val), snapped))


def query_camera_focus_capabilities(camera_id: int) -> Dict[str, Any]:
    """
    Detects whether /dev/video{camera_id} supports software focus control (autofocus and/or manual focus).
    Non-exclusive: safe to call even while OpenCV is actively streaming the camera.
    """
    device_key = get_camera_device_key(camera_id)
    result: Dict[str, Any] = {
        "supported": False,
        "has_auto": False,
        "has_manual": False,
        "min": 0,
        "max": 255,
        "step": 1,
        "default": 0,
        "current": 0,
        "auto_enabled": False,
        "device_key": device_key,
    }

    if fcntl is None or not sys.platform.startswith("linux"):
        return result

    dev_path = f"/dev/video{camera_id}"
    if not os.path.exists(dev_path):
        return result

    fd = -1
    try:
        try:
            fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
        except PermissionError:
            fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)

        auto_info = _v4l2_query_ctrl(fd, _V4L2_CID_FOCUS_AUTO)
        abs_info = _v4l2_query_ctrl(fd, _V4L2_CID_FOCUS_ABSOLUTE)

        if auto_info is not None:
            result["has_auto"] = True
            cur_auto = _v4l2_get_ctrl(fd, _V4L2_CID_FOCUS_AUTO)
            result["auto_enabled"] = bool(cur_auto) if cur_auto is not None else bool(auto_info["default"])

        if abs_info is not None:
            result["has_manual"] = True
            result["min"] = int(abs_info["min"])
            result["max"] = int(abs_info["max"])
            result["step"] = max(1, int(abs_info["step"]))
            result["default"] = int(abs_info["default"])
            cur_abs = _v4l2_get_ctrl(fd, _V4L2_CID_FOCUS_ABSOLUTE)
            result["current"] = int(cur_abs) if cur_abs is not None else int(abs_info["default"])

        result["supported"] = bool(result["has_auto"] or result["has_manual"])
        return result
    except OSError:
        return result
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def set_camera_focus(
    camera_id: int,
    auto_focus: bool,
    focus_value: Optional[int] = None,
    caps: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Applies Auto Focus (on/off) and optional Manual Focus absolute value via V4L2.
    Safe to call live while the camera is streaming.
    """
    if fcntl is None or not sys.platform.startswith("linux"):
        return False

    dev_path = f"/dev/video{camera_id}"
    if not os.path.exists(dev_path):
        return False

    if caps is None:
        caps = query_camera_focus_capabilities(camera_id)
    if not caps.get("supported", False):
        return False

    fd = -1
    try:
        fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
        ok = True

        if caps.get("has_auto", False):
            ok = _v4l2_set_ctrl(fd, _V4L2_CID_FOCUS_AUTO, 1 if auto_focus else 0) and ok

        if (not auto_focus) and caps.get("has_manual", False) and focus_value is not None:
            snapped = snap_focus_value(focus_value, caps["min"], caps["max"], caps["step"])
            if not _v4l2_set_ctrl(fd, _V4L2_CID_FOCUS_ABSOLUTE, snapped):
                # Some UVC webcams need a brief moment after disabling autofocus before accepting focus_absolute
                time.sleep(0.02)
                ok = _v4l2_set_ctrl(fd, _V4L2_CID_FOCUS_ABSOLUTE, snapped) and ok

        return ok
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def load_camera_focus_settings() -> Dict[str, Dict[str, Any]]:
    """Loads persisted per-camera manual focus settings from camera_focus_config.json."""
    if not FOCUS_CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(FOCUS_CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_camera_focus_setting(device_key: str, focus_value: int) -> None:
    """Persists the manual focus slider value for a specific camera device name."""
    try:
        data = load_camera_focus_settings()
        data[str(device_key)] = {"focus_value": int(focus_value)}
        FOCUS_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        FOCUS_CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def get_initial_focus_for_camera(
    camera_id: int,
    caps: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, int]:
    """
    Returns (auto_focus, focus_value) for initial setup.
    Auto Focus is always OFF by default; manual focus restores the last saved value
    for this camera if present, else its hardware default.
    """
    if caps is None:
        caps = query_camera_focus_capabilities(camera_id)
    default_val = int(caps.get("default", caps.get("current", 0)))
    saved = load_camera_focus_settings().get(caps.get("device_key", ""), {})
    raw_val = saved.get("focus_value", default_val)
    try:
        focus_val = snap_focus_value(int(raw_val), caps["min"], caps["max"], caps["step"])
    except Exception:
        focus_val = default_val
    return False, focus_val


def apply_default_camera_focus(camera_id: int) -> Optional[Dict[str, Any]]:
    """
    If camera_id supports software focus, turns Auto Focus OFF and applies the saved/default
    manual focus value. Returns capabilities dict (or None if unsupported).
    """
    caps = query_camera_focus_capabilities(camera_id)
    if not caps.get("supported", False):
        return None
    auto_focus, focus_val = get_initial_focus_for_camera(camera_id, caps)
    set_camera_focus(camera_id, auto_focus=auto_focus, focus_value=focus_val, caps=caps)
    return caps


def open_video_capture(
    camera_id: int,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
):
    """
    Opens an OpenCV VideoCapture using V4L2 on Linux and requests MJPG pixel format.
    MJPG is required by MJPG-only USB cameras (e.g. DJI Osmo Action 4, UVC webcams)
    and avoids USB bandwidth saturation when running two cameras simultaneously.
    YUYV-only cameras ignore the MJPG request and keep their native format.
    Also enforces default manual focus (Auto Focus OFF) for cameras with software focus control.
    """
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is not installed.")

    cap = None
    if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    if cap is None or not cap.isOpened():
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        cap = cv2.VideoCapture(camera_id)

    if cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
        except Exception:
            pass
        try:
            apply_default_camera_focus(camera_id)
        except Exception:
            pass

    return cap
