#!/usr/bin/env python3
"""
UR5e LeRobot Benchmark Experiment Suite Utilities.

Provides deterministic nested subset splitting with a fixed held-out validation
set, persistent study state management (for safe pause/resume), tidy CSV
exports for research papers, and publication-ready comparison plots (PNG + SVG).
"""

from __future__ import annotations

import csv
import datetime
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_dataset_splits(
    num_episodes: int,
    fractions: Sequence[float],
    val_ratio: float = 0.10,
    seed: int = 42,
    subset_mode: str = "nested_random",
) -> Dict[str, Any]:
    """
    Build deterministic episode splits for a single dataset across multiple data fractions.

    1. Holds out a fixed stratified validation set (`val_ratio` of episodes) first so
       EVERY data fraction (100%, 75%, 50%, 25%) is evaluated on the exact same unseen episodes.
    2. Builds strictly nested training subsets from the remaining training pool:
       25% ⊂ 50% ⊂ 75% ⊂ 100%, so differences across fractions reflect data quantity rather
       than random subset luck.
    """
    if num_episodes <= 0:
        raise ValueError(f"Dataset has no episodes (num_episodes={num_episodes}).")

    rng = random.Random(int(seed))
    val_episodes: List[int] = []

    if val_ratio > 0.0 and num_episodes >= 5:
        n_val = max(1, int(round(num_episodes * float(val_ratio))))
        n_val = min(n_val, num_episodes - 1)
        val_set = set()
        for b in range(n_val):
            lo = int(b * num_episodes / n_val)
            hi = max(lo + 1, int((b + 1) * num_episodes / n_val))
            val_set.add(rng.randrange(lo, hi))
        val_episodes = sorted(val_set)

    val_set_lookup = set(val_episodes)
    train_pool = [e for e in range(num_episodes) if e not in val_set_lookup]

    if subset_mode == "nested_random":
        rng.shuffle(train_pool)
    elif subset_mode == "chronological":
        train_pool = sorted(train_pool)
    else:
        rng.shuffle(train_pool)

    # Sort fractions descending so larger fractions appear first in manifest
    unique_fracs = sorted(set(round(float(f), 4) for f in fractions if 0.0 < float(f) <= 1.0), reverse=True)
    splits_by_fraction: Dict[str, Dict[str, Any]] = {}

    for frac in unique_fracs:
        pct_key = _format_pct_key(frac)
        n_keep = max(1, int(round(len(train_pool) * frac)))
        n_keep = min(n_keep, len(train_pool))
        train_eps = sorted(train_pool[:n_keep])
        ignored_eps = sorted(train_pool[n_keep:])
        splits_by_fraction[pct_key] = {
            "fraction": frac,
            "pct_label": pct_key,
            "n_train_episodes": len(train_eps),
            "n_val_episodes": len(val_episodes),
            "n_ignored_episodes": len(ignored_eps),
            "train_episodes": train_eps,
            "val_episodes": list(val_episodes),
            "ignored_episodes": ignored_eps,
        }

    return {
        "num_episodes": num_episodes,
        "val_ratio": val_ratio,
        "split_seed": int(seed),
        "subset_mode": subset_mode,
        "val_episodes": val_episodes,
        "train_pool_size": len(train_pool),
        "fractions": splits_by_fraction,
    }


def _format_pct_key(frac: float) -> str:
    pct = frac * 100.0
    if abs(pct - round(pct)) < 1e-3:
        return f"{int(round(pct))}pct"
    return f"{pct:.1f}pct"


def parse_fractions_text(text: str) -> List[float]:
    """Parse comma-separated fractions or percentages (e.g. '100, 75, 50, 25' or '1.0, 0.5')."""
    out: List[float] = []
    for tok in text.replace("%", "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = float(tok)
        if val > 1.0:
            val = val / 100.0
        if 0.0 < val <= 1.0:
            out.append(round(val, 4))
    return sorted(set(out), reverse=True)


def parse_int_list_text(text: str) -> List[int]:
    """Parse comma-separated positive integers (e.g. '42, 123' or '20000, 40000, 60000')."""
    out: List[int] = []
    for tok in text.replace("k", "000").replace("K", "000").split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(round(float(tok)))
        if val > 0:
            out.append(val)
    return sorted(set(out))


def build_study_plan(
    study_name: str,
    study_dir: Path,
    datasets_cfg: List[Dict[str, Any]],
    fractions: Sequence[float],
    seeds: Sequence[int],
    val_ratio: float,
    subset_mode: str,
    subset_only_stats: bool,
    global_hparams: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Create deterministic `study_config`, `split_manifest`, and ordered `runs` list.

    Runs are interleaved by fraction descending (e.g. 100% A, 100% B -> 75% A, 75% B -> ...)
    so you get side-by-side A-vs-B results as early as possible during a long run.
    """
    split_seed = int(seeds[0]) if seeds else 42
    split_manifest: Dict[str, Any] = {
        "study_name": study_name,
        "created_at": datetime.datetime.now().isoformat(),
        "val_ratio": val_ratio,
        "subset_mode": subset_mode,
        "split_seed": split_seed,
        "datasets": {},
    }

    for ds in datasets_cfg:
        ds_label = ds["label"]
        n_eps = int(ds["total_episodes"])
        split_manifest["datasets"][ds_label] = {
            "dataset_path": str(Path(ds["path"]).resolve()),
            "dataset_name": Path(ds["path"]).name,
            "total_episodes": n_eps,
            "total_frames": int(ds.get("total_frames", 0)),
            **compute_dataset_splits(
                num_episodes=n_eps,
                fractions=fractions,
                val_ratio=val_ratio,
                seed=split_seed,
                subset_mode=subset_mode,
            ),
        }

    runs: List[Dict[str, Any]] = []
    sorted_fracs = sorted(set(round(float(f), 4) for f in fractions if 0.0 < float(f) <= 1.0), reverse=True)
    seed_list = [int(s) for s in seeds] if seeds else [42]

    for seed in seed_list:
        for frac in sorted_fracs:
            pct_key = _format_pct_key(frac)
            for ds in datasets_cfg:
                ds_label = ds["label"]
                ds_split = split_manifest["datasets"][ds_label]["fractions"][pct_key]
                run_id = f"{ds_label}_{pct_key}_s{seed}"
                run_dir = study_dir / "runs" / run_id
                runs.append({
                    "run_id": run_id,
                    "enabled": True,
                    "dataset_label": ds_label,
                    "dataset_name": Path(ds["path"]).name,
                    "dataset_path": str(Path(ds["path"]).resolve()),
                    "fraction": frac,
                    "pct_label": pct_key,
                    "seed": seed,
                    "n_train_episodes": ds_split["n_train_episodes"],
                    "n_val_episodes": ds_split["n_val_episodes"],
                    "n_ignored_episodes": ds_split["n_ignored_episodes"],
                    "train_episodes": ds_split["train_episodes"],
                    "val_episodes": ds_split["val_episodes"],
                    "output_dir": str(run_dir),
                    "status": "PENDING",
                    "steps_completed": 0,
                    "total_steps": int(global_hparams.get("training_steps", 50000)),
                    "best_val_loss": None,
                    "best_val_step": None,
                    "best_val_joint_mae_deg": None,
                    "best_val_gripper_mae_mm": None,
                    "elapsed_sec": 0.0,
                    "error": None,
                })

    study_config = {
        "study_name": study_name,
        "study_dir": str(study_dir.resolve()),
        "created_at": datetime.datetime.now().isoformat(),
        "datasets": datasets_cfg,
        "fractions": sorted_fracs,
        "seeds": seed_list,
        "val_ratio": val_ratio,
        "subset_mode": subset_mode,
        "subset_only_stats": bool(subset_only_stats),
        "global_hparams": global_hparams,
    }
    return study_config, split_manifest, runs


def save_study_files(
    study_dir: Path,
    study_config: Dict[str, Any],
    split_manifest: Dict[str, Any],
    runs: List[Dict[str, Any]],
) -> None:
    study_dir.mkdir(parents=True, exist_ok=True)
    with open(study_dir / "study_config.json", "w", encoding="utf-8") as f:
        json.dump(study_config, f, indent=2)
    with open(study_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)
    save_study_state(study_dir, runs)


def save_study_state(study_dir: Path, runs: List[Dict[str, Any]]) -> None:
    study_dir.mkdir(parents=True, exist_ok=True)
    state_payload = {
        "updated_at": datetime.datetime.now().isoformat(),
        "runs": runs,
    }
    tmp = study_dir / "study_state.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state_payload, f, indent=2)
    tmp.replace(study_dir / "study_state.json")


def load_study_files(study_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    study_config = json.loads((study_dir / "study_config.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((study_dir / "split_manifest.json").read_text(encoding="utf-8"))
    state_data = json.loads((study_dir / "study_state.json").read_text(encoding="utf-8"))
    runs = state_data.get("runs", [])
    # Reset any stale RUNNING status from a crashed/interrupted session back to PENDING
    for r in runs:
        if r.get("status") == "RUNNING":
            r["status"] = "PENDING"
    return study_config, split_manifest, runs


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def read_run_csv(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = _safe_float(row.get("step"))
            if step is None:
                continue
            rows.append({
                "step": int(step),
                "train_loss": _safe_float(row.get("train_loss")),
                "val_loss": _safe_float(row.get("val_loss")),
                "learning_rate": _safe_float(row.get("learning_rate")),
                "elapsed_sec": _safe_float(row.get("elapsed_sec")),
                "steps_per_sec": _safe_float(row.get("steps_per_sec")),
                "val_l1": _safe_float(row.get("val_l1")),
                "val_kl": _safe_float(row.get("val_kl")),
                "val_joint_mae_deg": _safe_float(row.get("val_joint_mae_deg")),
                "val_gripper_mae_mm": _safe_float(row.get("val_gripper_mae_mm")),
                "epochs_seen": _safe_float(row.get("epochs_seen")),
                "peak_vram_gb": _safe_float(row.get("peak_vram_gb")),
            })
    return rows


def export_study_results(study_dir: Path) -> Dict[str, Any]:
    """
    Export paper-ready CSV tables (`summary_table.csv`, `all_curves.csv`,
    `checkpoint_index.csv`) and publication plots (PNG + SVG) into `<study_dir>/exports/`.
    """
    study_dir = Path(study_dir).resolve()
    study_config, split_manifest, runs = load_study_files(study_dir)
    exports_dir = study_dir / "exports"
    plots_dir = exports_dir / "plots"
    exports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    ckpt_rows: List[Dict[str, Any]] = []

    for r in runs:
        run_dir = Path(r["output_dir"])
        log_csv = run_dir / "train_log.csv"
        parsed = read_run_csv(log_csv)

        # Collect tidy curve rows
        for pt in parsed:
            curve_rows.append({
                "run_id": r["run_id"],
                "dataset_label": r["dataset_label"],
                "dataset_name": r["dataset_name"],
                "data_fraction": r["fraction"],
                "pct_label": r["pct_label"],
                "seed": r["seed"],
                **pt,
            })

        # Compute summary stats from log + run state
        val_pts = [pt for pt in parsed if pt["val_loss"] is not None]
        best_pt = min(val_pts, key=lambda x: x["val_loss"]) if val_pts else None
        last_pt = parsed[-1] if parsed else None
        last_val_pt = val_pts[-1] if val_pts else None
        sps_vals = [pt["steps_per_sec"] for pt in parsed if pt["steps_per_sec"] is not None and pt["steps_per_sec"] > 0]
        vram_vals = [pt["peak_vram_gb"] for pt in parsed if pt["peak_vram_gb"] is not None]

        # Frame count lookup from training_info if present
        n_train_frames = r.get("n_train_frames")
        n_val_frames = r.get("n_val_frames")

        summary_rows.append({
            "run_id": r["run_id"],
            "dataset_label": r["dataset_label"],
            "dataset_name": r["dataset_name"],
            "data_fraction": r["fraction"],
            "pct_label": r["pct_label"],
            "seed": r["seed"],
            "status": r.get("status", "UNKNOWN"),
            "n_train_episodes": r.get("n_train_episodes"),
            "n_val_episodes": r.get("n_val_episodes"),
            "n_ignored_episodes": r.get("n_ignored_episodes"),
            "n_train_frames": n_train_frames,
            "n_val_frames": n_val_frames,
            "steps_completed": last_pt["step"] if last_pt else r.get("steps_completed", 0),
            "total_steps": r.get("total_steps"),
            "epochs_completed": last_pt["epochs_seen"] if last_pt else None,
            "best_val_loss": best_pt["val_loss"] if best_pt else r.get("best_val_loss"),
            "best_val_step": best_pt["step"] if best_pt else r.get("best_val_step"),
            "best_val_l1": best_pt["val_l1"] if best_pt else None,
            "best_val_kl": best_pt["val_kl"] if best_pt else None,
            "best_val_joint_mae_deg": best_pt["val_joint_mae_deg"] if best_pt else r.get("best_val_joint_mae_deg"),
            "best_val_gripper_mae_mm": best_pt["val_gripper_mae_mm"] if best_pt else r.get("best_val_gripper_mae_mm"),
            "final_train_loss": last_pt["train_loss"] if last_pt else None,
            "final_val_loss": last_val_pt["val_loss"] if last_val_pt else None,
            "final_val_joint_mae_deg": last_val_pt["val_joint_mae_deg"] if last_val_pt else None,
            "train_time_sec": last_pt["elapsed_sec"] if last_pt else r.get("elapsed_sec"),
            "avg_steps_per_sec": round(float(np.mean(sps_vals)), 2) if sps_vals else None,
            "peak_vram_gb": round(float(max(vram_vals)), 2) if vram_vals else None,
            "best_checkpoint_path": str(run_dir / "best_checkpoint") if (run_dir / "best_checkpoint" / "config.json").exists() else "",
        })

        # Index every saved checkpoint for this run
        candidates: List[Tuple[str, Path]] = []
        if (run_dir / "best_checkpoint" / "config.json").exists():
            candidates.append(("best_checkpoint", run_dir / "best_checkpoint"))
        if (run_dir / "checkpoint" / "config.json").exists():
            candidates.append(("final_checkpoint", run_dir / "checkpoint"))
        steps_dir = run_dir / "checkpoints"
        if steps_dir.exists():
            for sub in sorted(steps_dir.iterdir()):
                if sub.is_dir() and (sub / "config.json").exists():
                    candidates.append((sub.name, sub))

        for kind, ckpt_p in candidates:
            t_info = {}
            info_f = ckpt_p / "training_info.json"
            if info_f.exists():
                try:
                    t_info = json.loads(info_f.read_text(encoding="utf-8"))
                except Exception:
                    t_info = {}
            m = t_info.get("metrics") or {}
            ckpt_rows.append({
                "run_id": r["run_id"],
                "dataset_label": r["dataset_label"],
                "data_fraction": r["fraction"],
                "pct_label": r["pct_label"],
                "seed": r["seed"],
                "checkpoint_kind": kind,
                "step": t_info.get("step"),
                "val_loss": t_info.get("val_loss"),
                "val_l1": m.get("val_l1"),
                "val_kl": m.get("val_kl"),
                "val_joint_mae_deg": m.get("val_joint_mae_deg"),
                "val_gripper_mae_mm": m.get("val_gripper_mae_mm"),
                "epochs_seen": m.get("epochs_seen"),
                "checkpoint_path": str(ckpt_p),
            })

    # Write CSV files
    summary_csv = exports_dir / "summary_table.csv"
    _write_dicts_to_csv(summary_csv, summary_rows)

    curves_csv = exports_dir / "all_curves.csv"
    _write_dicts_to_csv(curves_csv, curve_rows)

    ckpts_csv = exports_dir / "checkpoint_index.csv"
    _write_dicts_to_csv(ckpts_csv, ckpt_rows)

    # Generate publication-ready plots
    generated_plots = _generate_paper_plots(study_config, summary_rows, curve_rows, plots_dir)
    live_chart = exports_dir / "live_comparison.png"
    render_live_comparison_chart(study_dir, live_chart, curve_rows=curve_rows)

    return {
        "exports_dir": str(exports_dir),
        "summary_csv": str(summary_csv),
        "curves_csv": str(curves_csv),
        "checkpoints_csv": str(ckpts_csv),
        "plots": generated_plots,
        "live_chart": str(live_chart) if live_chart.exists() else None,
        "num_summary_rows": len(summary_rows),
        "num_curve_rows": len(curve_rows),
        "num_checkpoints": len(ckpt_rows),
    }


def _write_dicts_to_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})


def _fraction_color_map(fracs: Sequence[float]) -> Dict[float, str]:
    palette = ["#38bdf8", "#22c55e", "#f59e0b", "#f43f5e", "#a855f7", "#14b8a6"]
    sorted_f = sorted(set(fracs), reverse=True)
    return {f: palette[i % len(palette)] for i, f in enumerate(sorted_f)}


def _generate_paper_plots(
    study_config: Dict[str, Any],
    summary_rows: List[Dict[str, Any]],
    curve_rows: List[Dict[str, Any]],
    plots_dir: Path,
) -> List[str]:
    """Generate light-background, publication-quality PNG (300 DPI) + SVG plots."""
    saved: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return saved

    ds_labels = [d["label"] for d in study_config.get("datasets", [])]
    if not ds_labels:
        ds_labels = sorted(set(r["dataset_label"] for r in summary_rows))
    linestyles = ["-", "--", ":", "-."]
    markers = ["o", "s", "^", "D"]
    ds_style = {lbl: (linestyles[i % len(linestyles)], markers[i % len(markers)]) for i, lbl in enumerate(ds_labels)}

    fracs = sorted(set(r["data_fraction"] for r in summary_rows if r.get("data_fraction") is not None), reverse=True)
    frac_colors = _fraction_color_map(fracs)

    # 1. Validation Loss Learning Curves (Val Loss vs Steps)
    val_curves = [r for r in curve_rows if r.get("val_loss") is not None]
    if val_curves:
        fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
        by_run: Dict[str, List[Dict[str, Any]]] = {}
        for r in val_curves:
            by_run.setdefault(r["run_id"], []).append(r)
        for run_id, pts in by_run.items():
            pts = sorted(pts, key=lambda x: x["step"])
            lbl_ds = pts[0]["dataset_label"]
            frac = pts[0]["data_fraction"]
            ls, mk = ds_style.get(lbl_ds, ("-", "o"))
            col = frac_colors.get(frac, "#1f77b4")
            ax.plot(
                [p["step"] for p in pts],
                [p["val_loss"] for p in pts],
                linestyle=ls,
                color=col,
                linewidth=2.0,
                marker=mk,
                markersize=3.5,
                alpha=0.92,
                label=f"{lbl_ds} ({int(round(frac * 100))}%)",
            )
        ax.set_title(f"{study_config.get('study_name', 'Benchmark')}: Validation Loss vs. Training Steps", fontweight="bold")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Validation Loss (Held-Out Episodes)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(ncol=2, fontsize=8.5, frameon=True)
        fig.tight_layout()
        for ext in ("png", "svg"):
            p = plots_dir / f"val_loss_curves.{ext}"
            fig.savefig(p, dpi=300)
            saved.append(str(p))
        plt.close(fig)

    # 2. Data Efficiency Scaling Curve (Best Val Loss & Joint MAE vs % of Dataset)
    valid_sum = [r for r in summary_rows if r.get("best_val_loss") is not None]
    if valid_sum:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=300)
        ds_colors = ["#0284c7", "#ea580c", "#16a34a", "#9333ea"]

        for i, lbl_ds in enumerate(ds_labels):
            sub = [r for r in valid_sum if r["dataset_label"] == lbl_ds]
            if not sub:
                continue
            by_f: Dict[float, List[Dict[str, Any]]] = {}
            for r in sub:
                by_f.setdefault(r["data_fraction"], []).append(r)
            xs = sorted(by_f.keys())
            xp = [x * 100.0 for x in xs]
            ls, mk = ds_style.get(lbl_ds, ("-", "o"))
            col = ds_colors[i % len(ds_colors)]

            y_val_mean = [float(np.mean([r["best_val_loss"] for r in by_f[x]])) for x in xs]
            y_val_std = [float(np.std([r["best_val_loss"] for r in by_f[x]])) for x in xs]
            axes[0].errorbar(xp, y_val_mean, yerr=y_val_std if any(s > 0 for s in y_val_std) else None,
                             color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=6, capsize=4, label=lbl_ds)

            mae_xs, mae_mean, mae_std = [], [], []
            for x in xs:
                vals = [r["best_val_joint_mae_deg"] for r in by_f[x] if r.get("best_val_joint_mae_deg") is not None]
                if vals:
                    mae_xs.append(x * 100.0)
                    mae_mean.append(float(np.mean(vals)))
                    mae_std.append(float(np.std(vals)))
            if mae_xs:
                axes[1].errorbar(mae_xs, mae_mean, yerr=mae_std if any(s > 0 for s in mae_std) else None,
                                 color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=6, capsize=4, label=lbl_ds)

        axes[0].set_title("Data Efficiency: Best Validation Loss", fontweight="bold")
        axes[0].set_xlabel("Training Dataset Fraction (%)")
        axes[0].set_ylabel("Best Validation Loss (lower is better)")
        axes[0].grid(True, linestyle="--", alpha=0.35)
        axes[0].legend()

        axes[1].set_title("Data Efficiency: Held-Out Joint MAE", fontweight="bold")
        axes[1].set_xlabel("Training Dataset Fraction (%)")
        axes[1].set_ylabel("Mean Joint Action Error (deg, lower is better)")
        axes[1].grid(True, linestyle="--", alpha=0.35)
        axes[1].legend()

        fig.tight_layout()
        for ext in ("png", "svg"):
            p = plots_dir / f"data_efficiency.{ext}"
            fig.savefig(p, dpi=300)
            saved.append(str(p))
        plt.close(fig)

    # 3. Joint MAE vs Training Steps (Compute Efficiency)
    mae_curves = [r for r in curve_rows if r.get("val_joint_mae_deg") is not None]
    if mae_curves:
        fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
        by_run = {}
        for r in mae_curves:
            by_run.setdefault(r["run_id"], []).append(r)
        for run_id, pts in by_run.items():
            pts = sorted(pts, key=lambda x: x["step"])
            lbl_ds = pts[0]["dataset_label"]
            frac = pts[0]["data_fraction"]
            ls, mk = ds_style.get(lbl_ds, ("-", "o"))
            col = frac_colors.get(frac, "#1f77b4")
            ax.plot(
                [p["step"] for p in pts],
                [p["val_joint_mae_deg"] for p in pts],
                linestyle=ls,
                color=col,
                linewidth=2.0,
                marker=mk,
                markersize=3.5,
                alpha=0.92,
                label=f"{lbl_ds} ({int(round(frac * 100))}%)",
            )
        ax.set_title(f"{study_config.get('study_name', 'Benchmark')}: Held-Out Joint MAE (deg) vs. Steps", fontweight="bold")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Deployment-Mode Joint MAE (degrees)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(ncol=2, fontsize=8.5, frameon=True)
        fig.tight_layout()
        for ext in ("png", "svg"):
            p = plots_dir / f"joint_mae_curves.{ext}"
            fig.savefig(p, dpi=300)
            saved.append(str(p))
        plt.close(fig)

    return saved


def render_live_comparison_chart(
    study_dir: Path,
    output_png: Path,
    curve_rows: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Render a dark-themed multi-run validation loss overlay chart for the live GUI dashboard."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    study_dir = Path(study_dir).resolve()
    try:
        study_config, _, runs = load_study_files(study_dir)
    except Exception:
        return None

    if curve_rows is None:
        curve_rows = []
        for r in runs:
            for pt in read_run_csv(Path(r["output_dir"]) / "train_log.csv"):
                curve_rows.append({
                    "run_id": r["run_id"],
                    "dataset_label": r["dataset_label"],
                    "data_fraction": r["fraction"],
                    **pt,
                })

    val_pts = [r for r in curve_rows if r.get("val_loss") is not None]
    if not val_pts:
        return None

    ds_labels = [d["label"] for d in study_config.get("datasets", [])]
    linestyles = ["-", "--", ":", "-."]
    ds_ls = {lbl: linestyles[i % len(linestyles)] for i, lbl in enumerate(ds_labels)}
    fracs = sorted(set(r["data_fraction"] for r in val_pts), reverse=True)
    frac_colors = _fraction_color_map(fracs)

    fig, ax = plt.subplots(figsize=(8.0, 4.0), dpi=130)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")

    by_run: Dict[str, List[Dict[str, Any]]] = {}
    for pt in val_pts:
        by_run.setdefault(pt["run_id"], []).append(pt)

    for run_id, pts in by_run.items():
        pts = sorted(pts, key=lambda x: x["step"])
        lbl_ds = pts[0]["dataset_label"]
        frac = pts[0]["data_fraction"]
        ax.plot(
            [p["step"] for p in pts],
            [p["val_loss"] for p in pts],
            linestyle=ds_ls.get(lbl_ds, "-"),
            color=frac_colors.get(frac, "#38bdf8"),
            linewidth=2.0,
            marker="o",
            markersize=3.0,
            label=f"{lbl_ds} {int(round(frac * 100))}%",
        )

    ax.set_title("Live Validation Loss Comparison (Solid = Dataset A, Dashed = Dataset B)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.set_xlabel("Training Steps", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Validation Loss", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, linestyle="--", alpha=0.25, color="#475569")
    leg = ax.legend(ncol=2, fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    if leg:
        leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_png
