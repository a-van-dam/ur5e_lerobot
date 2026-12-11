"""
Reusable PyQt6 software focus control bar for V4L2 webcams.

Automatically probes the assigned /dev/videoN device:
- If the camera exposes V4L2 focus controls (e.g. Logitech HD Webcam C525),
  shows an 'Auto Focus' checkbox (OFF by default) and a manual Focus slider
  (enabled whenever Auto Focus is OFF).
- If the camera does not support software focus (e.g. fixed-focus OsmoAction4),
  the control bar stays hidden so the viewport remains uncluttered.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSlider,
)

from hardware.camera_utils import (
    get_initial_focus_for_camera,
    query_camera_focus_capabilities,
    save_camera_focus_setting,
    set_camera_focus,
    snap_focus_value,
)


class CameraFocusBar(QFrame):
    """Compact auto/manual focus control strip bound to a single camera index."""

    focus_changed = pyqtSignal(int, bool, int)  # (camera_id, auto_focus, focus_value)

    def __init__(self, camera_id: int, parent=None):
        super().__init__(parent)
        self.camera_id: int = int(camera_id)
        self._caps: Dict[str, Any] = {}
        self._last_sent_val: Optional[int] = None

        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet("""
            CameraFocusBar {
                background-color: #0f172a;
                border: 1px solid #1e293b;
                border-radius: 5px;
            }
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 3, 8, 3)
        layout.setSpacing(8)

        self.lbl_icon = QLabel("🔍 Focus:")
        self.lbl_icon.setStyleSheet("color: #94a3b8; font-size: 10px; font-weight: bold;")
        layout.addWidget(self.lbl_icon)

        self.chk_autofocus = QCheckBox("Auto Focus")
        self.chk_autofocus.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_autofocus.setChecked(False)  # OFF by default
        self.chk_autofocus.setStyleSheet("""
            QCheckBox {
                color: #cbd5e1;
                font-size: 10px;
                font-weight: bold;
                spacing: 4px;
            }
            QCheckBox::indicator {
                width: 13px;
                height: 13px;
                border-radius: 3px;
                border: 1px solid #475569;
                background-color: #0b1120;
            }
            QCheckBox::indicator:checked {
                background-color: #0284c7;
                border: 1px solid #38bdf8;
            }
        """)
        self.chk_autofocus.setToolTip(
            "Enable/disable camera hardware Auto Focus (OFF by default to prevent focus hunting during recording/rollouts)."
        )
        self.chk_autofocus.toggled.connect(self._on_autofocus_toggled)
        layout.addWidget(self.chk_autofocus)

        self.slider_focus = QSlider(Qt.Orientation.Horizontal)
        self.slider_focus.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider_focus.setRange(0, 255)
        self.slider_focus.setSingleStep(5)
        self.slider_focus.setPageStep(15)
        self.slider_focus.setToolTip("Adjust manual camera focus (active when Auto Focus is unchecked).")
        self.slider_focus.setStyleSheet("""
            QSlider::groove:horizontal {
                height: 4px;
                background: #1e293b;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #38bdf8;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal:disabled {
                background: #334155;
            }
            QSlider::handle:horizontal {
                background: #e2e8f0;
                border: 1px solid #38bdf8;
                width: 12px;
                height: 12px;
                margin: -4px 0;
                border-radius: 6px;
            }
            QSlider::handle:horizontal:disabled {
                background: #475569;
                border: 1px solid #334155;
            }
        """)
        self.slider_focus.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.slider_focus, stretch=1)

        self.lbl_value = QLabel("--")
        self.lbl_value.setFixedWidth(36)
        self.lbl_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_value.setStyleSheet("color: #38bdf8; font-family: monospace; font-size: 10px; font-weight: bold;")
        layout.addWidget(self.lbl_value)

        self.refresh_capabilities(apply_initial=True)

    @property
    def is_supported(self) -> bool:
        return bool(self._caps.get("supported", False))

    def set_camera_id(self, camera_id: int, apply_initial: bool = True):
        """Rebinds this focus bar to a different /dev/videoN device and re-probes capabilities."""
        self.camera_id = int(camera_id)
        self._last_sent_val = None
        self.refresh_capabilities(apply_initial=apply_initial)

    def refresh_capabilities(self, apply_initial: bool = False):
        """Probes V4L2 focus support for self.camera_id and updates visibility/range."""
        caps = query_camera_focus_capabilities(self.camera_id)
        self._caps = caps

        if not caps.get("supported", False):
            self.setVisible(False)
            return

        has_auto = bool(caps.get("has_auto", False))
        has_manual = bool(caps.get("has_manual", False))
        min_v = int(caps.get("min", 0))
        max_v = int(caps.get("max", 255))
        step_v = max(1, int(caps.get("step", 1)))

        if apply_initial:
            auto_on, focus_val = get_initial_focus_for_camera(self.camera_id, caps)
        else:
            auto_on = self.chk_autofocus.isChecked() if has_auto else False
            focus_val = snap_focus_value(self.slider_focus.value(), min_v, max_v, step_v)

        self.chk_autofocus.blockSignals(True)
        self.slider_focus.blockSignals(True)

        self.chk_autofocus.setVisible(has_auto)
        self.chk_autofocus.setChecked(auto_on)

        self.slider_focus.setVisible(has_manual)
        self.slider_focus.setRange(min_v, max_v)
        self.slider_focus.setSingleStep(step_v)
        self.slider_focus.setPageStep(max(step_v * 3, (max_v - min_v) // 10))
        self.slider_focus.setValue(focus_val)
        self.slider_focus.setEnabled(has_manual and (not auto_on))

        self.chk_autofocus.blockSignals(False)
        self.slider_focus.blockSignals(False)

        self._update_value_label(auto_on, focus_val)
        self.setVisible(True)

        if apply_initial:
            self._last_sent_val = focus_val
            set_camera_focus(self.camera_id, auto_focus=auto_on, focus_value=focus_val, caps=caps)

    def _update_value_label(self, auto_on: bool, focus_val: int):
        if auto_on:
            self.lbl_value.setText("AUTO")
            self.lbl_value.setStyleSheet("color: #f59e0b; font-family: monospace; font-size: 10px; font-weight: bold;")
        else:
            self.lbl_value.setText(f"{focus_val}")
            self.lbl_value.setStyleSheet("color: #38bdf8; font-family: monospace; font-size: 10px; font-weight: bold;")

    def _on_autofocus_toggled(self, checked: bool):
        if not self.is_supported:
            return
        has_manual = bool(self._caps.get("has_manual", False))
        self.slider_focus.setEnabled(has_manual and (not checked))

        focus_val = snap_focus_value(
            self.slider_focus.value(),
            self._caps.get("min", 0),
            self._caps.get("max", 255),
            self._caps.get("step", 1),
        )
        self._update_value_label(checked, focus_val)
        self._last_sent_val = focus_val
        set_camera_focus(self.camera_id, auto_focus=checked, focus_value=focus_val, caps=self._caps)
        if not checked:
            save_camera_focus_setting(self._caps.get("device_key", f"video{self.camera_id}"), focus_val)
        self.focus_changed.emit(self.camera_id, checked, focus_val)

    def _on_slider_changed(self, raw_val: int):
        if not self.is_supported or self.chk_autofocus.isChecked():
            return
        snapped = snap_focus_value(
            raw_val,
            self._caps.get("min", 0),
            self._caps.get("max", 255),
            self._caps.get("step", 1),
        )
        if snapped != raw_val:
            self.slider_focus.blockSignals(True)
            self.slider_focus.setValue(snapped)
            self.slider_focus.blockSignals(False)

        if self._last_sent_val == snapped:
            return

        self._last_sent_val = snapped
        self._update_value_label(False, snapped)
        set_camera_focus(self.camera_id, auto_focus=False, focus_value=snapped, caps=self._caps)
        save_camera_focus_setting(self._caps.get("device_key", f"video{self.camera_id}"), snapped)
        self.focus_changed.emit(self.camera_id, False, snapped)
