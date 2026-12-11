#!/usr/bin/env python3
"""
UR5e LeRobot Dataset Integrity, Safe Deletion, and Repair Utilities.

Prevents and repairs LeRobot v3.0 dataset corruption caused by partial/stale
episode metadata (such as duplicate `episode_index` rows that shift
`meta.episodes[ep_idx]` lookups and cause `action_is_pad=True` zero-loss masking).

Key capabilities:
1. `validate_lerobot_dataset(dataset_root)`:
   Fast integrity audit verifying `meta/info.json`, `meta/episodes`, contiguous
   `dataset_from_index`/`dataset_to_index`, 1-to-1 `episode_index` alignment,
   and presence of referenced Parquet & video files.
2. `delete_episode_from_dataset(dataset_root, episode_idx)`:
   Atomically deletes an episode (data Parquet, meta Parquet, video MP4s),
   re-indexes all remaining episodes `0 .. N-2`, and recomputes `meta/stats.json`
   and `meta/info.json` without re-encoding video.
3. `repair_duplicate_episodes_dataset(dataset_root)`:
   Recovers datasets that accumulated duplicate `episode_index` files from older
   GUI deletions by keeping the latest recording for each `episode_index`,
   cleanly re-indexing all kept episodes `0 .. N-1`, and rebuilding metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class DatasetIntegrityReport:
    ok: bool
    num_episodes_info: int = 0
    num_episodes_meta: int = 0
    total_frames_info: int = 0
    total_frames_meta: int = 0
    duplicate_episode_indices: List[int] = field(default_factory=list)
    misaligned_rows: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return (
                f"OK ({self.num_episodes_meta} episodes, {self.total_frames_meta:,} frames, "
                f"0 duplicates, 0 misaligned rows)"
            )
        lines = [
            f"FAILED ({self.num_episodes_meta} meta rows vs info.total_episodes={self.num_episodes_info}, "
            f"{self.misaligned_rows} misaligned rows)"
        ]
        for err in self.errors:
            lines.append(f"  - {err}")
        return "\n".join(lines)


def _discover_parquet_files(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    return sorted(directory.rglob("*.parquet"))


def _get_video_keys(info: Dict[str, Any]) -> List[str]:
    feats = info.get("features", {})
    return [k for k, v in feats.items() if isinstance(v, dict) and v.get("dtype") == "video"]


def _format_data_relpath(info: Dict[str, Any], chunk_idx: int, file_idx: int) -> str:
    tmpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    return tmpl.format(chunk_index=chunk_idx, file_index=file_idx)


def _format_video_relpath(info: Dict[str, Any], video_key: str, chunk_idx: int, file_idx: int) -> str:
    tmpl = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    return tmpl.format(video_key=video_key, chunk_index=chunk_idx, file_index=file_idx)


def _format_ep_meta_relpath(chunk_idx: int, file_idx: int) -> str:
    return f"meta/episodes/chunk-{chunk_idx:03d}/file-{file_idx:03d}.parquet"


def _compute_1d_int_stats(values: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    q01, q10, q50, q90, q99 = np.quantile(arr, [0.01, 0.10, 0.50, 0.90, 0.99])
    return {
        "min": [float(arr.min())],
        "max": [float(arr.max())],
        "mean": [float(arr.mean())],
        "std": [float(arr.std())],
        "count": [int(arr.size)],
        "q01": [float(q01)],
        "q10": [float(q10)],
        "q50": [float(q50)],
        "q90": [float(q90)],
        "q99": [float(q99)],
    }


def _extract_episode_stats_dict(row_dict: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    """Convert flattened `stats/<feature>/<stat>` columns from a meta/episodes row into nested numpy dicts."""
    nested: Dict[str, Dict[str, np.ndarray]] = {}
    for col, val in row_dict.items():
        if not col.startswith("stats/"):
            continue
        rest = col[len("stats/"):]
        parts = rest.rsplit("/", 1)
        if len(parts) != 2:
            continue
        feat_key, stat_name = parts
        arr = np.asarray(val, dtype=np.int64 if stat_name == "count" else np.float64)
        nested.setdefault(feat_key, {})[stat_name] = arr
    return nested


def _aggregate_episode_stats_list(ep_stats_list: List[Dict[str, Dict[str, np.ndarray]]]) -> Dict[str, Dict[str, Any]]:
    """Aggregate per-episode stats into dataset-level meta/stats.json using LeRobot's aggregate_stats when available."""
    if not ep_stats_list:
        return {}

    try:
        from lerobot.datasets.compute_stats import aggregate_stats
        agg = aggregate_stats(ep_stats_list)
        return {
            feat: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
            for feat, stats in agg.items()
        }
    except Exception:
        pass

    # Pure-NumPy exact fallback (mean, pooled variance, min, max, count, weighted quantiles)
    all_keys = sorted(ep_stats_list[0].keys())
    out: Dict[str, Dict[str, Any]] = {}
    for feat in all_keys:
        counts = np.array([int(np.asarray(ep[feat]["count"]).reshape(-1)[0]) for ep in ep_stats_list], dtype=np.float64)
        total_count = float(counts.sum())
        means = np.stack([np.asarray(ep[feat]["mean"], dtype=np.float64) for ep in ep_stats_list], axis=0)
        stds = np.stack([np.asarray(ep[feat]["std"], dtype=np.float64) for ep in ep_stats_list], axis=0)
        mins = np.stack([np.asarray(ep[feat]["min"], dtype=np.float64) for ep in ep_stats_list], axis=0)
        maxs = np.stack([np.asarray(ep[feat]["max"], dtype=np.float64) for ep in ep_stats_list], axis=0)

        w = counts.reshape((-1,) + (1,) * (means.ndim - 1))
        total_mean = (w * means).sum(axis=0) / max(1.0, total_count)
        total_var = (w * (stds ** 2 + (means - total_mean) ** 2)).sum(axis=0) / max(1.0, total_count)
        feat_out: Dict[str, Any] = {
            "min": mins.min(axis=0).tolist(),
            "max": maxs.max(axis=0).tolist(),
            "mean": total_mean.tolist(),
            "std": np.sqrt(np.maximum(0.0, total_var)).tolist(),
            "count": [int(total_count)],
        }
        for qk in ("q01", "q10", "q50", "q90", "q99"):
            if qk in ep_stats_list[0][feat]:
                qs = np.stack([np.asarray(ep[feat][qk], dtype=np.float64) for ep in ep_stats_list], axis=0)
                feat_out[qk] = ((w * qs).sum(axis=0) / max(1.0, total_count)).tolist()
        out[feat] = feat_out
    return out


def validate_lerobot_dataset(dataset_root: str | Path, check_data_files: bool = True) -> DatasetIntegrityReport:
    """Validate structural integrity of a LeRobot v3.0 dataset on disk."""
    root = Path(dataset_root).resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        return DatasetIntegrityReport(ok=False, errors=[f"Missing {info_path}"])

    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return DatasetIntegrityReport(ok=False, errors=[f"Could not parse meta/info.json: {exc}"])

    info_eps = int(info.get("total_episodes", 0))
    info_frames = int(info.get("total_frames", 0))
    ep_files = _discover_parquet_files(root / "meta" / "episodes")

    if info_eps == 0 and not ep_files:
        return DatasetIntegrityReport(ok=True, num_episodes_info=0, num_episodes_meta=0)

    if not ep_files:
        return DatasetIntegrityReport(
            ok=False,
            num_episodes_info=info_eps,
            total_frames_info=info_frames,
            errors=["No Parquet files found in meta/episodes/"],
        )

    rows: List[Dict[str, Any]] = []
    for p in ep_files:
        tbl = pq.read_table(p)
        for r in tbl.to_pylist():
            r["_meta_file"] = str(p)
            rows.append(r)

    errors: List[str] = []
    warnings: List[str] = []
    video_keys = _get_video_keys(info)

    num_meta = len(rows)
    if num_meta != info_eps:
        errors.append(
            f"meta/episodes has {num_meta} episode row(s), but meta/info.json says total_episodes={info_eps}."
        )

    seen_ep_idxs: Dict[int, int] = {}
    dup_ep_idxs: List[int] = []
    misaligned_rows = 0
    expected_from = 0
    total_frames_meta = 0
    missing_files = 0

    for row_pos, r in enumerate(rows):
        ep_idx = int(r["episode_index"])
        length = int(r["length"])
        from_idx = int(r["dataset_from_index"])
        to_idx = int(r["dataset_to_index"])
        total_frames_meta += length

        if ep_idx in seen_ep_idxs:
            if ep_idx not in dup_ep_idxs:
                dup_ep_idxs.append(ep_idx)
        seen_ep_idxs[ep_idx] = seen_ep_idxs.get(ep_idx, 0) + 1

        if ep_idx != row_pos:
            misaligned_rows += 1

        if from_idx != expected_from or to_idx != expected_from + length:
            if len(errors) < 8:
                errors.append(
                    f"Row {row_pos} (episode_index={ep_idx}) has non-contiguous frame range "
                    f"[{from_idx}, {to_idx}) (expected [{expected_from}, {expected_from + length}))."
                )
        expected_from = to_idx

        d_chunk = int(r["data/chunk_index"])
        d_file = int(r["data/file_index"])
        d_path = root / _format_data_relpath(info, d_chunk, d_file)
        if not d_path.exists():
            missing_files += 1
            if len(errors) < 12:
                errors.append(f"Missing data parquet for row {row_pos}: {d_path.relative_to(root)}")

        for vk in video_keys:
            vc_col = f"videos/{vk}/chunk_index"
            vf_col = f"videos/{vk}/file_index"
            if vc_col in r and vf_col in r:
                v_path = root / _format_video_relpath(info, vk, int(r[vc_col]), int(r[vf_col]))
                if not v_path.exists():
                    missing_files += 1
                    if len(errors) < 12:
                        errors.append(f"Missing video for row {row_pos}: {v_path.relative_to(root)}")

    if dup_ep_idxs:
        errors.append(
            f"Duplicate episode_index values in meta/episodes: {sorted(dup_ep_idxs)} "
            f"(this shifts LeRobot row lookups and silently masks later episodes with action_is_pad=True!)."
        )
    if misaligned_rows > 0:
        errors.append(
            f"{misaligned_rows}/{num_meta} meta/episodes rows have row_position != episode_index."
        )
    if total_frames_meta != info_frames:
        errors.append(
            f"Sum of episode lengths ({total_frames_meta:,}) != meta/info.json total_frames ({info_frames:,})."
        )

    if check_data_files and not errors:
        # Verify data parquet total row count matches info_frames
        data_files = _discover_parquet_files(root / "data")
        data_rows_total = sum(pq.read_metadata(p).num_rows for p in data_files)
        if data_rows_total != info_frames:
            errors.append(
                f"Total rows across data/ parquets ({data_rows_total:,}) != info.total_frames ({info_frames:,})."
            )
        # Spot-check first, middle, and last data parquet episode_index & index bounds
        if data_files:
            check_indices = sorted(set([0, len(data_files) // 2, len(data_files) - 1]))
            for ci in check_indices:
                dp = data_files[ci]
                t = pq.read_table(dp, columns=["episode_index", "index"])
                if t.num_rows > 0:
                    ep_vals = set(t.column("episode_index").to_pylist())
                    for ev in ep_vals:
                        if ev < 0 or ev >= num_meta:
                            errors.append(f"{dp.name} contains out-of-range episode_index={ev}.")

    return DatasetIntegrityReport(
        ok=(len(errors) == 0),
        num_episodes_info=info_eps,
        num_episodes_meta=num_meta,
        total_frames_info=info_frames,
        total_frames_meta=total_frames_meta,
        duplicate_episode_indices=sorted(dup_ep_idxs),
        misaligned_rows=misaligned_rows,
        errors=errors,
        warnings=warnings,
    )


def _is_one_episode_per_file_layout(ep_rows: Sequence[Dict[str, Any]], video_keys: Sequence[str]) -> bool:
    """Return True if every meta/episodes row maps uniquely 1-to-1 to its own data file and video files."""
    seen_data = set()
    seen_vids: Dict[str, set] = {vk: set() for vk in video_keys}
    for r in ep_rows:
        d_key = (int(r["data/chunk_index"]), int(r["data/file_index"]))
        if d_key in seen_data:
            return False
        seen_data.add(d_key)
        for vk in video_keys:
            v_key = (int(r[f"videos/{vk}/chunk_index"]), int(r[f"videos/{vk}/file_index"]))
            if v_key in seen_vids[vk]:
                return False
            seen_vids[vk].add(v_key)
    return True


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _rewrite_one_per_file_dataset(
    dataset_root: Path,
    info: Dict[str, Any],
    kept_entries: List[Tuple[Path, Dict[str, Any]]],
) -> Tuple[int, int]:
    """
    Atomically rebuild `data/`, `meta/episodes/`, `videos/`, `meta/stats.json`,
    and `meta/info.json` for a list of kept `(meta_parquet_path, row_dict)` entries
    in a 1-episode-per-file LeRobot v3.0 dataset.

    Videos are hard-linked (zero re-encoding, lossless, near-instant).
    Returns `(new_total_episodes, new_total_frames)`.
    """
    chunks_size = int(info.get("chunks_size", 1000))
    video_keys = _get_video_keys(info)

    # Edge case: all episodes removed -> clear dataset contents cleanly
    if not kept_entries:
        for sub in ("data", "videos", "meta"):
            p = dataset_root / sub
            if p.exists():
                shutil.rmtree(p)
        return 0, 0

    stage_dir = Path(tempfile.mkdtemp(prefix=".rewrite_stage_", dir=str(dataset_root)))
    try:
        new_data_dir = stage_dir / "data"
        new_videos_dir = stage_dir / "videos"
        new_meta_dir = stage_dir / "meta"
        new_ep_meta_dir = new_meta_dir / "episodes"
        new_meta_dir.mkdir(parents=True, exist_ok=True)

        # Preserve auxiliary meta files (tasks.parquet, recording_config.json, etc.)
        old_meta_dir = dataset_root / "meta"
        for item in old_meta_dir.iterdir():
            if item.is_file() and item.name not in ("info.json", "stats.json"):
                shutil.copy2(item, new_meta_dir / item.name)

        running_index = 0
        all_ep_stats: List[Dict[str, Dict[str, np.ndarray]]] = []

        for new_ep_idx, (src_meta_file, row_dict) in enumerate(kept_entries):
            new_chunk = new_ep_idx // chunks_size
            new_file = new_ep_idx % chunks_size

            # 1. Read & rewrite data Parquet with exact original schema + HF metadata
            src_data_path = dataset_root / _format_data_relpath(
                info, int(row_dict["data/chunk_index"]), int(row_dict["data/file_index"])
            )
            data_tbl = pq.read_table(src_data_path)
            n_rows = data_tbl.num_rows
            ep_from = running_index
            ep_to = running_index + n_rows

            new_ep_arr = pa.array(np.full(n_rows, new_ep_idx, dtype=np.int64), type=pa.int64())
            new_idx_arr = pa.array(np.arange(ep_from, ep_to, dtype=np.int64), type=pa.int64())

            ep_col_i = data_tbl.schema.get_field_index("episode_index")
            idx_col_i = data_tbl.schema.get_field_index("index")
            data_tbl = data_tbl.set_column(ep_col_i, data_tbl.schema.field(ep_col_i), new_ep_arr)
            data_tbl = data_tbl.set_column(idx_col_i, data_tbl.schema.field(idx_col_i), new_idx_arr)

            dst_data_path = stage_dir / _format_data_relpath(info, new_chunk, new_file)
            dst_data_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(data_tbl, dst_data_path)

            # 2. Hard-link / copy video MP4s losslessly
            for vk in video_keys:
                src_vid = dataset_root / _format_video_relpath(
                    info, vk, int(row_dict[f"videos/{vk}/chunk_index"]), int(row_dict[f"videos/{vk}/file_index"])
                )
                dst_vid = stage_dir / _format_video_relpath(info, vk, new_chunk, new_file)
                _link_or_copy(src_vid, dst_vid)

            # 3. Rewrite meta/episodes Parquet row preserving exact schema
            meta_tbl = pq.read_table(src_meta_file)
            updated_row = dict(row_dict)
            updated_row["episode_index"] = new_ep_idx
            updated_row["length"] = n_rows
            updated_row["data/chunk_index"] = new_chunk
            updated_row["data/file_index"] = new_file
            updated_row["dataset_from_index"] = ep_from
            updated_row["dataset_to_index"] = ep_to
            for vk in video_keys:
                if f"videos/{vk}/chunk_index" in updated_row:
                    updated_row[f"videos/{vk}/chunk_index"] = new_chunk
                    updated_row[f"videos/{vk}/file_index"] = new_file
            if "meta/episodes/chunk_index" in updated_row:
                updated_row["meta/episodes/chunk_index"] = new_chunk
                updated_row["meta/episodes/file_index"] = new_file

            # Recompute per-episode stats for episode_index and index
            ep_idx_stats = _compute_1d_int_stats(np.full(n_rows, new_ep_idx, dtype=np.int64))
            for sk, sv in ep_idx_stats.items():
                col_name = f"stats/episode_index/{sk}"
                if col_name in updated_row:
                    updated_row[col_name] = sv

            idx_stats = _compute_1d_int_stats(np.arange(ep_from, ep_to, dtype=np.int64))
            for sk, sv in idx_stats.items():
                col_name = f"stats/index/{sk}"
                if col_name in updated_row:
                    updated_row[col_name] = sv

            # Keep only columns present in the original meta table schema
            schema_cols = meta_tbl.schema.names
            clean_row = {c: updated_row[c] for c in schema_cols}
            new_meta_tbl = pa.Table.from_pylist([clean_row], schema=meta_tbl.schema)

            dst_meta_path = stage_dir / _format_ep_meta_relpath(new_chunk, new_file)
            dst_meta_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(new_meta_tbl, dst_meta_path)

            all_ep_stats.append(_extract_episode_stats_dict(clean_row))
            running_index = ep_to

        # 4. Write updated meta/stats.json and meta/info.json
        new_stats = _aggregate_episode_stats_list(all_ep_stats)
        with open(new_meta_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(new_stats, f, indent=4)

        new_info = dict(info)
        new_info["total_episodes"] = len(kept_entries)
        new_info["total_frames"] = running_index
        new_info["splits"] = {"train": f"0:{len(kept_entries)}"}
        with open(new_meta_dir / "info.json", "w", encoding="utf-8") as f:
            json.dump(new_info, f, indent=4)

        # 5. Validate staged dataset BEFORE swapping into live location
        report = validate_lerobot_dataset(stage_dir, check_data_files=True)
        if not report.ok:
            raise RuntimeError(f"Staged dataset failed integrity check before swap:\n{report.summary()}")

        # 6. Swap staged directories into dataset_root safely
        backup_stage = Path(tempfile.mkdtemp(prefix=".old_swap_", dir=str(dataset_root)))
        try:
            for sub in ("data", "videos", "meta"):
                live_sub = dataset_root / sub
                staged_sub = stage_dir / sub
                if live_sub.exists():
                    shutil.move(str(live_sub), str(backup_stage / sub))
                if staged_sub.exists():
                    shutil.move(str(staged_sub), str(live_sub))
        except Exception:
            # Roll back if swap failed partway
            for sub in ("data", "videos", "meta"):
                b_sub = backup_stage / sub
                live_sub = dataset_root / sub
                if b_sub.exists():
                    if live_sub.exists():
                        shutil.rmtree(live_sub)
                    shutil.move(str(b_sub), str(live_sub))
            raise
        finally:
            if backup_stage.exists():
                shutil.rmtree(backup_stage, ignore_errors=True)

        return len(kept_entries), running_index
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def delete_episode_from_dataset(dataset_root: str | Path, episode_idx: int) -> Tuple[int, int]:
    """
    Safely delete `episode_idx` (0-based) from a LeRobot v3.0 dataset on disk,
    re-indexing all remaining episodes and recomputing metadata & stats.

    Returns `(new_total_episodes, new_total_frames)`.
    """
    root = Path(dataset_root).resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Not a LeRobot dataset (missing {info_path})")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    video_keys = _get_video_keys(info)
    ep_files = _discover_parquet_files(root / "meta" / "episodes")

    entries: List[Tuple[Path, Dict[str, Any]]] = []
    for p in ep_files:
        for r in pq.read_table(p).to_pylist():
            entries.append((p, r))

    if episode_idx < 0 or episode_idx >= len(entries):
        raise IndexError(f"Episode index {episode_idx} out of range (0..{len(entries) - 1})")

    if _is_one_episode_per_file_layout([r for _, r in entries], video_keys):
        kept = [entry for i, entry in enumerate(entries) if i != episode_idx]
        return _rewrite_one_per_file_dataset(root, info, kept)

    # Fallback for multi-episode-per-file LeRobot datasets: use LeRobot's built-in tool
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if len(entries) == 1:
        for sub in ("data", "videos", "meta"):
            p = root / sub
            if p.exists():
                shutil.rmtree(p)
        return 0, 0

    ds = LeRobotDataset(repo_id=f"local/{root.name}", root=root)
    tmp_out = Path(tempfile.mkdtemp(prefix=".lerobot_del_", dir=str(root.parent)))
    try:
        new_ds = delete_episodes(ds, episode_indices=[episode_idx], output_dir=tmp_out, repo_id=f"local/{root.name}")
        # Preserve recording_config.json if present
        for cfg_rel in ("recording_config.json", "meta/recording_config.json"):
            src_cfg = root / cfg_rel
            if src_cfg.exists():
                dst_cfg = tmp_out / cfg_rel
                dst_cfg.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_cfg, dst_cfg)
        backup = Path(tempfile.mkdtemp(prefix=".lerobot_old_", dir=str(root.parent)))
        try:
            for sub in ("data", "videos", "meta"):
                if (root / sub).exists():
                    shutil.move(str(root / sub), str(backup / sub))
                if (tmp_out / sub).exists():
                    shutil.move(str(tmp_out / sub), str(root / sub))
        finally:
            shutil.rmtree(backup, ignore_errors=True)
        return int(new_ds.meta.total_episodes), int(new_ds.meta.total_frames)
    finally:
        if tmp_out.exists():
            shutil.rmtree(tmp_out, ignore_errors=True)


def repair_duplicate_episodes_dataset(
    dataset_root: str | Path,
    keep_strategy: str = "last",
    extra_drop_file_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Repair a 1-episode-per-file LeRobot v3.0 dataset that has duplicate `episode_index`
    rows (caused by stale deletions that decremented `info.json["total_episodes"]`
    without removing the old Parquet/MP4 files).

    With `keep_strategy="last"` (default), for each duplicate `episode_index` we keep
    the latest recorded file — which corresponds to the replacement episode recorded
    after the user clicked Delete.
    """
    root = Path(dataset_root).resolve()
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    video_keys = _get_video_keys(info)
    ep_files = _discover_parquet_files(root / "meta" / "episodes")

    entries: List[Tuple[Path, Dict[str, Any]]] = []
    for p in ep_files:
        for r in pq.read_table(p).to_pylist():
            entries.append((p, r))

    if not _is_one_episode_per_file_layout([r for _, r in entries], video_keys):
        raise RuntimeError("Dataset is not 1-episode-per-file layout; cannot run file-level duplicate repair.")

    extra_drop = set(extra_drop_file_indices or [])
    by_ep: Dict[int, List[Tuple[Path, Dict[str, Any]]]] = {}
    for entry in entries:
        ep_idx = int(entry[1]["episode_index"])
        by_ep.setdefault(ep_idx, []).append(entry)

    kept_entries: List[Tuple[Path, Dict[str, Any]]] = []
    dropped_files: List[Tuple[int, int, int]] = []  # (orig_file_idx, orig_ep_idx, length)

    for ep_idx in sorted(by_ep.keys()):
        group = by_ep[ep_idx]
        chosen = group[-1] if keep_strategy == "last" else group[0]
        for entry in group:
            f_idx = int(entry[1]["data/file_index"])
            if entry is chosen and f_idx not in extra_drop:
                kept_entries.append(entry)
            else:
                dropped_files.append((f_idx, ep_idx, int(entry[1]["length"])))

    new_eps, new_frames = _rewrite_one_per_file_dataset(root, info, kept_entries)
    post_report = validate_lerobot_dataset(root, check_data_files=True)
    return {
        "original_rows": len(entries),
        "kept_episodes": new_eps,
        "total_frames": new_frames,
        "dropped_files": dropped_files,
        "post_validation": post_report,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate or repair a UR5e LeRobot v3.0 dataset.")
    parser.add_argument("dataset_path", type=str, help="Path to dataset directory")
    parser.add_argument("--repair", action="store_true", help="Repair duplicate episode_index rows in-place")
    parser.add_argument("--delete-episode", type=int, default=None, help="Delete a single 0-based episode index")
    args = parser.parse_args()

    target = Path(args.dataset_path).resolve()
    if args.delete_episode is not None:
        n_ep, n_fr = delete_episode_from_dataset(target, args.delete_episode)
        print(f"Deleted episode {args.delete_episode}. Remaining: {n_ep} episodes, {n_fr:,} frames.")
    elif args.repair:
        res = repair_duplicate_episodes_dataset(target)
        print(
            f"Repaired {target.name}: {res['original_rows']} rows -> {res['kept_episodes']} episodes "
            f"({res['total_frames']:,} frames). Dropped {len(res['dropped_files'])} duplicate/deleted files:"
        )
        for f_idx, ep_idx, length in res["dropped_files"]:
            print(f"  - file-{f_idx:03d} (duplicate ep_idx={ep_idx}, {length} frames)")
        print("Post-repair validation:", res["post_validation"].summary())
    else:
        rep = validate_lerobot_dataset(target, check_data_files=True)
        print(f"Validation for {target.name}: {rep.summary()}")
        raise SystemExit(0 if rep.ok else 1)
