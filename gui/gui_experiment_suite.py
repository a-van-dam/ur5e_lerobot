#!/usr/bin/env python3
"""
UR5e LeRobot — Multi-Dataset Benchmark & Experiment Suite Studio (PyQt6).

Designed for controlled research-paper comparisons (e.g. Reference-Path-Assisted
vs. No-Reference-Path demonstrations across 100% / 75% / 50% / 25% data budgets):
- Select two datasets and configure one shared set of global hyperparameters.
- Automatically builds a fixed held-out validation split per dataset and strictly
  nested training subsets (25% ⊂ 50% ⊂ 75% ⊂ 100%) without duplicating data on disk.
- Runs all queued models sequentially on GPU with safe pause/skip/resume persistence.
- Tracks step-by-step train/val loss, L1, KL, deployment-mode joint MAE (deg),
  gripper MAE (mm), epochs, and peak VRAM.
- Exports paper-ready CSV tables (`summary_table.csv`, `all_curves.csv`,
  `checkpoint_index.csv`) and publication-ready PNG + SVG plots automatically.

Usage:
    python gui_experiment_suite.py
"""

from __future__ import annotations

import datetime
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from PyQt6.QtCore import (
    QObject,
    QThread,
    QTimer,
    Qt,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from training.dataset_utils import validate_lerobot_dataset
from training.experiment_utils import (
    build_study_plan,
    export_study_results,
    load_study_files,
    parse_fractions_text,
    parse_int_list_text,
    render_live_comparison_chart,
    save_study_files,
    save_study_state,
)
from training.train_robot import (
    AVAILABLE_OPTIMIZERS,
    DEFAULT_CHUNK_SIZE,
    GRAD_CLIP_NORM,
    LEROBOT_AVAILABLE,
    LEROBOT_IMPORT_ERROR,
    RobotTrainer,
)


# =============================================================================
# 1. Thread-Safe Console Redirector & Live Comparison Chart Widget
# =============================================================================

class ConsoleLogEmitter(QObject):
    log_signal = pyqtSignal(str)

    def __init__(self, original_stream):
        super().__init__()
        self.original_stream = original_stream

    def write(self, text: str):
        if self.original_stream:
            try:
                self.original_stream.write(text)
                self.original_stream.flush()
            except Exception:
                pass
        if text.strip():
            self.log_signal.emit(text)

    def flush(self):
        if self.original_stream:
            try:
                self.original_stream.flush()
            except Exception:
                pass


class ComparisonPlotWidget(QFrame):
    """Displays the live overlaid validation-loss comparison chart across queued runs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet("""
            ComparisonPlotWidget {
                background-color: #0b1120;
                border: 1px solid #1e293b;
                border-radius: 8px;
            }
        """)
        self.pixmap: Optional[QPixmap] = None
        self.setMinimumHeight(250)

    def set_image(self, path: str | Path):
        p = Path(path)
        if p.exists():
            pm = QPixmap(str(p))
            if not pm.isNull():
                self.pixmap = pm
                self.update()

    def clear_image(self):
        self.pixmap = None
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = self.rect()

        if self.pixmap and not self.pixmap.isNull():
            scaled = self.pixmap.scaled(
                rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (rect.width() - scaled.width()) // 2
            y = (rect.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
        else:
            painter.setPen(QPen(QColor("#334155"), 1, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(rect.adjusted(12, 12, -12, -12), 6, 6)
            painter.setPen(QColor("#64748b"))
            painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                "📈 Live Multi-Run Validation Comparison\n(Curves overlay automatically after the first validation step)",
            )


# =============================================================================
# 2. Sequential Multi-Run Benchmark Background Worker
# =============================================================================

class ExperimentSuiteWorker(QThread):
    run_started = pyqtSignal(int, dict)          # queue_idx, run_dict
    step_progress = pyqtSignal(int, dict)        # queue_idx, metrics
    run_finished = pyqtSignal(int, dict)         # queue_idx, updated_run_dict
    chart_updated = pyqtSignal(str)              # path to live_comparison.png
    suite_finished = pyqtSignal(str, dict)       # status ("COMPLETED"/"PAUSED"/"ABORTED"), export_info

    def __init__(
        self,
        study_dir: Path,
        study_config: Dict[str, Any],
        runs: List[Dict[str, Any]],
        parent=None,
    ):
        super().__init__(parent)
        self.study_dir = Path(study_dir).resolve()
        self.study_config = dict(study_config)
        self.runs = [dict(r) for r in runs]
        self._active_trainer: Optional[RobotTrainer] = None
        self._pause_after_current = False
        self._skip_current = False
        self._abort_all = False

    def request_pause_after_current(self):
        self._pause_after_current = True

    def request_skip_current(self):
        self._skip_current = True
        if self._active_trainer is not None:
            self._active_trainer.abort()

    def request_abort_all(self):
        self._abort_all = True
        if self._active_trainer is not None:
            self._active_trainer.abort()

    def run(self):
        global_hp = self.study_config.get("global_hparams", {})
        subset_only_stats = bool(self.study_config.get("subset_only_stats", True))
        study_name = self.study_config.get("study_name", self.study_dir.name)
        live_chart_path = self.study_dir / "exports" / "live_comparison.png"

        final_status = "COMPLETED"

        for idx, run_spec in enumerate(self.runs):
            if self._abort_all:
                final_status = "ABORTED"
                break
            if not run_spec.get("enabled", True):
                continue
            if run_spec.get("status") == "DONE":
                continue

            self._skip_current = False
            run_spec["status"] = "RUNNING"
            run_spec["error"] = None
            save_study_state(self.study_dir, self.runs)
            self.run_started.emit(idx, dict(run_spec))

            print("\n" + "#" * 74)
            print(
                f"  [SUITE RUN {idx + 1}/{len(self.runs)}] {run_spec['run_id']} | "
                f"Dataset={run_spec['dataset_label']} ({run_spec['pct_label']}) | "
                f"Train={run_spec['n_train_episodes']} eps, Val={run_spec['n_val_episodes']} eps, "
                f"Ignored={run_spec['n_ignored_episodes']} eps | Seed={run_spec['seed']}"
            )
            print("#" * 74 + "\n")

            t0 = time.time()
            try:
                def on_step(metrics: Dict[str, Any], q_idx: int = idx, r_ref: Dict[str, Any] = run_spec):
                    r_ref["steps_completed"] = int(metrics.get("step", r_ref.get("steps_completed", 0)))
                    r_ref["elapsed_sec"] = time.time() - t0
                    if metrics.get("val_loss") is not None:
                        v = float(metrics["val_loss"])
                        if r_ref.get("best_val_loss") is None or v < float(r_ref["best_val_loss"]):
                            r_ref["best_val_loss"] = v
                            r_ref["best_val_step"] = r_ref["steps_completed"]
                            if metrics.get("val_joint_mae_deg") is not None:
                                r_ref["best_val_joint_mae_deg"] = float(metrics["val_joint_mae_deg"])
                            if metrics.get("val_gripper_mae_mm") is not None:
                                r_ref["best_val_gripper_mae_mm"] = float(metrics["val_gripper_mae_mm"])
                        # Refresh live multi-run chart on each validation eval
                        chart = render_live_comparison_chart(self.study_dir, live_chart_path)
                        if chart is not None:
                            self.chart_updated.emit(str(chart))
                    self.step_progress.emit(q_idx, metrics)

                exp_meta = {
                    "study_name": study_name,
                    "run_id": run_spec["run_id"],
                    "dataset_label": run_spec["dataset_label"],
                    "dataset_name": run_spec["dataset_name"],
                    "data_fraction": run_spec["fraction"],
                    "pct_label": run_spec["pct_label"],
                    "seed": run_spec["seed"],
                    "n_train_episodes": run_spec["n_train_episodes"],
                    "n_val_episodes": run_spec["n_val_episodes"],
                    "n_ignored_episodes": run_spec["n_ignored_episodes"],
                }

                trainer_kwargs = dict(global_hp)
                trainer_kwargs.update({
                    "dataset_path": run_spec["dataset_path"],
                    "output_dir": run_spec["output_dir"],
                    "seed": int(run_spec["seed"]),
                    "train_episode_indices": list(run_spec["train_episodes"]),
                    "val_episode_indices": list(run_spec["val_episodes"]),
                    "subset_only_stats": subset_only_stats,
                    "experiment_metadata": exp_meta,
                    "step_callback": on_step,
                })

                trainer = RobotTrainer(**trainer_kwargs)
                self._active_trainer = trainer
                res = trainer.run_training()
                self._active_trainer = None

                run_spec["steps_completed"] = int(res.get("steps_completed", 0))
                run_spec["elapsed_sec"] = float(res.get("total_time_s", time.time() - t0))
                run_spec["n_train_frames"] = res.get("n_train_frames")
                run_spec["n_val_frames"] = res.get("n_val_frames")
                if res.get("best_val_loss") is not None:
                    run_spec["best_val_loss"] = float(res["best_val_loss"])
                    run_spec["best_val_step"] = res.get("best_val_step")
                if res.get("best_val_joint_mae_deg") is not None:
                    run_spec["best_val_joint_mae_deg"] = float(res["best_val_joint_mae_deg"])
                if res.get("best_val_gripper_mae_mm") is not None:
                    run_spec["best_val_gripper_mae_mm"] = float(res["best_val_gripper_mae_mm"])

                if self._abort_all:
                    run_spec["status"] = "ABORTED"
                elif self._skip_current:
                    run_spec["status"] = "SKIPPED"
                elif res.get("status") == "COMPLETED":
                    run_spec["status"] = "DONE"
                else:
                    run_spec["status"] = "ABORTED"

            except Exception as exc:
                self._active_trainer = None
                traceback.print_exc()
                run_spec["status"] = "FAILED"
                run_spec["error"] = str(exc)
                run_spec["elapsed_sec"] = time.time() - t0
                print(f"[SUITE ERROR] Run '{run_spec['run_id']}' failed: {exc}")

            finally:
                self._active_trainer = None
                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                save_study_state(self.study_dir, self.runs)
                self.run_finished.emit(idx, dict(run_spec))

            # Auto-export CSVs and plots after every completed run
            try:
                export_info = export_study_results(self.study_dir)
                if export_info.get("live_chart"):
                    self.chart_updated.emit(export_info["live_chart"])
            except Exception as exp_err:
                print(f"[EXPORT WARNING] Incremental export failed: {exp_err}")

            if self._abort_all:
                final_status = "ABORTED"
                break
            if self._pause_after_current:
                final_status = "PAUSED"
                print("\n[SUITE] Paused cleanly after completing current run. Click 'Start / Resume Suite' to continue.")
                break

        try:
            final_export = export_study_results(self.study_dir)
            if final_export.get("live_chart"):
                self.chart_updated.emit(final_export["live_chart"])
        except Exception as err:
            final_export = {"error": str(err)}

        self.suite_finished.emit(final_status, final_export)


# =============================================================================
# 3. Main Experiment Suite Window
# =============================================================================

class UR5eExperimentSuiteStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UR5e LeRobot — Multi-Dataset Experiment & Benchmark Suite")
        self.resize(1440, 920)
        self.setMinimumSize(1240, 780)

        self.project_root = REPO_ROOT
        self.datasets_dir = self.project_root / "datasets"
        self.experiments_dir = self.project_root / "outputs" / "experiments"

        self.dataset_meta_cache: Dict[str, Dict[str, Any]] = {}
        self.current_study_config: Optional[Dict[str, Any]] = None
        self.current_split_manifest: Optional[Dict[str, Any]] = None
        self.current_runs: List[Dict[str, Any]] = []
        self.loaded_existing_study_dir: Optional[Path] = None

        self.suite_worker: Optional[ExperimentSuiteWorker] = None
        self.is_running = False
        self.active_run_idx: int = -1

        # Redirect stdout to live console
        self.log_emitter = ConsoleLogEmitter(sys.stdout)
        self.log_emitter.log_signal.connect(self.append_log_message)
        sys.stdout = self.log_emitter

        self.apply_theme()
        self.setup_ui()

        self.rescan_datasets()
        self.rebuild_queue_from_ui()

        self.gpu_timer = QTimer(self)
        self.gpu_timer.timeout.connect(self.update_gpu_telemetry)
        self.gpu_timer.start(2500)
        self.update_gpu_telemetry()

    # -------------------------------------------------------------------------
    # Theme (Identical Consistent Dark Mode to gui_trainer.py)
    # -------------------------------------------------------------------------
    def apply_theme(self):
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#090d16"))
        palette.setColor(QPalette.ColorRole.WindowText, QColor("#f8fafc"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#0f172a"))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#1e293b"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#f8fafc"))
        palette.setColor(QPalette.ColorRole.Button, QColor("#1e293b"))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor("#ffffff"))
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#0284c7"))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        self.setPalette(palette)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #090d16;
            }
            QWidget {
                color: #f8fafc;
                font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
                font-size: 12px;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 11px;
                letter-spacing: 0.5px;
                border: 1px solid #1e293b;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 14px;
                background-color: #0f172a;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 8px;
                color: #38bdf8;
            }
            QLabel {
                color: #cbd5e1;
                background-color: transparent;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 5px;
                padding: 4px 8px;
                color: #ffffff;
                font-size: 12px;
            }
            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
                border: 1px solid #38bdf8;
                background-color: #1a2538;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox QAbstractItemView {
                background-color: #1e293b;
                border: 1px solid #334155;
                selection-background-color: #0284c7;
                selection-color: #ffffff;
            }
            QPushButton {
                background-color: #1e293b;
                color: #ffffff;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 6px 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #334155;
                border-color: #64748b;
            }
            QPushButton:pressed {
                background-color: #0f172a;
            }
            QPushButton:disabled {
                background-color: #111827;
                color: #475569;
                border-color: #1f2937;
            }
            QTabWidget::pane {
                border: 1px solid #1e293b;
                border-radius: 6px;
                background-color: #0f172a;
            }
            QTabBar::tab {
                background: #1e293b;
                color: #94a3b8;
                padding: 6px 14px;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                margin-right: 2px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #0f172a;
                color: #38bdf8;
                border-bottom: 2px solid #38bdf8;
            }
            QScrollArea {
                background-color: #0f172a;
                border: none;
            }
            QScrollArea > QWidget > QWidget {
                background-color: #0f172a;
            }
            QWidget#tabScrollContent {
                background-color: #0f172a;
            }
            QCheckBox {
                color: #e2e8f0;
                spacing: 7px;
                background-color: transparent;
            }
            QCheckBox:disabled {
                color: #64748b;
            }
            QCheckBox::indicator {
                width: 15px;
                height: 15px;
                border-radius: 3px;
                border: 1px solid #475569;
                background-color: #1e293b;
            }
            QCheckBox::indicator:hover {
                border-color: #38bdf8;
            }
            QCheckBox::indicator:checked {
                background-color: #0284c7;
                border-color: #38bdf8;
            }
            QCheckBox::indicator:disabled {
                background-color: #0f172a;
                border-color: #334155;
            }
            QTableWidget {
                background-color: #0b1120;
                alternate-background-color: #111827;
                color: #e2e8f0;
                gridline-color: #1e293b;
                border: 1px solid #1e293b;
                border-radius: 6px;
                selection-background-color: #1e3a8a;
            }
            QHeaderView::section {
                background-color: #1e293b;
                color: #38bdf8;
                padding: 5px 6px;
                border: 1px solid #0f172a;
                font-weight: bold;
                font-size: 11px;
            }
            QSplitter::handle {
                background-color: #1e293b;
            }
            QStatusBar {
                background-color: #090d16;
                color: #94a3b8;
                border-top: 1px solid #1e293b;
            }
            QProgressBar {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 6px;
                text-align: center;
                color: #ffffff;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #38bdf8);
                border-radius: 5px;
            }
            QScrollBar:vertical {
                background: #0f172a;
                width: 10px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background: #334155;
                border-radius: 5px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #475569;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar:horizontal {
                background: #0f172a;
                height: 10px;
                border: none;
            }
            QScrollBar::handle:horizontal {
                background: #334155;
                border-radius: 5px;
                min-width: 20px;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
        """)

    def _wrap_in_dark_scroll(self, content_widget: QWidget) -> QScrollArea:
        content_widget.setObjectName("tabScrollContent")
        content_widget.setStyleSheet("QWidget#tabScrollContent { background-color: #0f172a; }")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background-color: #0f172a; border: none; }")
        scroll.viewport().setStyleSheet("background-color: #0f172a;")
        scroll.setWidget(content_widget)
        return scroll

    # -------------------------------------------------------------------------
    # Layout Setup
    # -------------------------------------------------------------------------
    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        root_layout = QHBoxLayout(main_widget)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        # ─── LEFT COLUMN: Study Setup, Global Hyperparameters, Run Queue ───
        left_container = QWidget()
        left_container.setMinimumWidth(560)
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        banner = QFrame()
        banner.setStyleSheet("background-color: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 10px;")
        banner_layout = QVBoxLayout(banner)
        banner_layout.setContentsMargins(4, 4, 4, 4)
        banner_title = QLabel("🔬 UR5e Benchmark & Experiment Suite")
        banner_title.setStyleSheet("font-size: 16px; font-weight: 800; color: #ffffff;")
        banner_sub = QLabel("Multi-Dataset Scaling Study • Nested Data Fractions • Paper Metrics & SVG Exports")
        banner_sub.setStyleSheet("font-size: 11px; color: #94a3b8;")
        banner_layout.addWidget(banner_title)
        banner_layout.addWidget(banner_sub)
        left_layout.addWidget(banner)

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(False)
        self.tabs.addTab(self.create_study_tab(), "1. Study && Datasets")
        self.tabs.addTab(self.create_hparams_tab(), "2. Global Hyperparams")
        self.tabs.addTab(self.create_queue_tab(), "3. Run Queue")
        left_layout.addWidget(self.tabs, stretch=1)
        splitter.addWidget(left_container)

        # ─── RIGHT COLUMN: Controls, Progress, Multi-Run Plot & Console ───
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        right_layout.addWidget(self.create_action_bar())
        right_layout.addWidget(self.create_kpi_card())

        mid_splitter = QSplitter(Qt.Orientation.Vertical)
        self.plot_widget = ComparisonPlotWidget()
        mid_splitter.addWidget(self.plot_widget)

        console_box = QGroupBox("BENCHMARK EXECUTION LOG")
        console_layout = QVBoxLayout(console_box)
        console_layout.setContentsMargins(8, 8, 8, 8)
        console_layout.setSpacing(6)

        self.console_output = QTextEdit()
        self.console_output.setReadOnly(True)
        self.console_output.setStyleSheet("""
            QTextEdit {
                background-color: #0b1120;
                color: #e2e8f0;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 11px;
                border: 1px solid #1e293b;
                border-radius: 6px;
                padding: 6px;
            }
        """)
        console_layout.addWidget(self.console_output, stretch=1)

        console_bar = QHBoxLayout()
        self.chk_autoscroll = QCheckBox("Auto-scroll output")
        self.chk_autoscroll.setChecked(True)
        console_bar.addWidget(self.chk_autoscroll)
        console_bar.addStretch()
        self.lbl_gpu_stats = QLabel("GPU: Monitoring...")
        self.lbl_gpu_stats.setStyleSheet("color: #38bdf8; font-weight: bold; font-size: 11px;")
        console_bar.addWidget(self.lbl_gpu_stats)
        btn_clear = QPushButton("Clear Log")
        btn_clear.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        btn_clear.clicked.connect(self.console_output.clear)
        console_bar.addWidget(btn_clear)
        console_layout.addLayout(console_bar)

        mid_splitter.addWidget(console_box)
        mid_splitter.setStretchFactor(0, 5)
        mid_splitter.setStretchFactor(1, 5)
        right_layout.addWidget(mid_splitter, stretch=1)

        splitter.addWidget(right_container)
        splitter.setStretchFactor(0, 44)
        splitter.setStretchFactor(1, 56)
        splitter.setSizes([610, 800])

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready. Configure datasets, fractions, and hyperparameters, then click Start Suite.")

    # -------------------------------------------------------------------------
    # Tab 1: Study & Datasets
    # -------------------------------------------------------------------------
    def create_study_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Study Name & Resume
        grp_study = QGroupBox("STUDY IDENTIFICATION && RESUME")
        g_st = QVBoxLayout(grp_study)
        g_st.setSpacing(6)

        row_name = QHBoxLayout()
        row_name.addWidget(QLabel("Study Name:"))
        self.edit_study_name = QLineEdit("ref_vs_noref_scaling_study")
        self.edit_study_name.textChanged.connect(self._on_study_settings_changed)
        row_name.addWidget(self.edit_study_name, stretch=1)

        btn_load = QPushButton("📂 Load / Resume Study...")
        btn_load.setToolTip("Load an existing study folder from outputs/experiments/ to inspect or resume unfinished runs")
        btn_load.clicked.connect(self.on_load_existing_study)
        row_name.addWidget(btn_load)
        g_st.addLayout(row_name)

        self.lbl_study_path = QLabel("")
        self.lbl_study_path.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_study_path.setWordWrap(True)
        g_st.addWidget(self.lbl_study_path)
        layout.addWidget(grp_study)

        # Dataset A & Dataset B
        grp_ds = QGroupBox("DATASETS TO COMPARE")
        g_ds = QVBoxLayout(grp_ds)
        g_ds.setSpacing(8)

        # Dataset A
        row_a_top = QHBoxLayout()
        lbl_a = QLabel("Dataset A:")
        lbl_a.setStyleSheet("font-weight: bold; color: #38bdf8;")
        row_a_top.addWidget(lbl_a)
        self.combo_ds_a = QComboBox()
        self.combo_ds_a.currentIndexChanged.connect(self._on_dataset_changed)
        row_a_top.addWidget(self.combo_ds_a, stretch=1)
        row_a_top.addWidget(QLabel("Label:"))
        self.edit_label_a = QLineEdit("with_ref")
        self.edit_label_a.setMaximumWidth(105)
        self.edit_label_a.textChanged.connect(self._on_study_settings_changed)
        row_a_top.addWidget(self.edit_label_a)
        g_ds.addLayout(row_a_top)

        self.lbl_meta_a = QLabel("Scanning...")
        self.lbl_meta_a.setStyleSheet("color: #94a3b8; font-size: 11px; padding-left: 8px;")
        self.lbl_meta_a.setWordWrap(True)
        g_ds.addWidget(self.lbl_meta_a)

        # Dataset B
        row_b_top = QHBoxLayout()
        self.chk_enable_ds_b = QCheckBox("Dataset B:")
        self.chk_enable_ds_b.setChecked(True)
        self.chk_enable_ds_b.setStyleSheet("font-weight: bold; color: #f59e0b;")
        self.chk_enable_ds_b.toggled.connect(self._on_dataset_changed)
        row_b_top.addWidget(self.chk_enable_ds_b)
        self.combo_ds_b = QComboBox()
        self.combo_ds_b.currentIndexChanged.connect(self._on_dataset_changed)
        row_b_top.addWidget(self.combo_ds_b, stretch=1)
        row_b_top.addWidget(QLabel("Label:"))
        self.edit_label_b = QLineEdit("no_ref")
        self.edit_label_b.setMaximumWidth(105)
        self.edit_label_b.textChanged.connect(self._on_study_settings_changed)
        row_b_top.addWidget(self.edit_label_b)
        g_ds.addLayout(row_b_top)

        self.lbl_meta_b = QLabel("Scanning...")
        self.lbl_meta_b.setStyleSheet("color: #94a3b8; font-size: 11px; padding-left: 8px;")
        self.lbl_meta_b.setWordWrap(True)
        g_ds.addWidget(self.lbl_meta_b)

        btn_rescan = QPushButton("🔄 Rescan && Audit Datasets")
        btn_rescan.clicked.connect(self.rescan_datasets)
        g_ds.addWidget(btn_rescan)
        layout.addWidget(grp_ds)

        # Data Fractions & Splitting Strategy
        grp_split = QGroupBox("DATA FRACTIONS && CONTROLLED SPLITTING")
        g_sp = QVBoxLayout(grp_split)
        g_sp.setSpacing(8)

        frac_row = QHBoxLayout()
        frac_row.addWidget(QLabel("Fractions:"))
        self.chk_frac_100 = QCheckBox("100%")
        self.chk_frac_100.setChecked(True)
        self.chk_frac_75 = QCheckBox("75%")
        self.chk_frac_75.setChecked(True)
        self.chk_frac_50 = QCheckBox("50%")
        self.chk_frac_50.setChecked(True)
        self.chk_frac_25 = QCheckBox("25%")
        self.chk_frac_25.setChecked(True)
        self.chk_frac_10 = QCheckBox("10%")
        self.chk_frac_10.setChecked(False)
        for cb in (self.chk_frac_100, self.chk_frac_75, self.chk_frac_50, self.chk_frac_25, self.chk_frac_10):
            cb.toggled.connect(self._on_study_settings_changed)
            frac_row.addWidget(cb)
        frac_row.addStretch()
        g_sp.addLayout(frac_row)

        custom_frac_row = QHBoxLayout()
        custom_frac_row.addWidget(QLabel("Extra Fractions (%):"))
        self.edit_extra_fracs = QLineEdit("")
        self.edit_extra_fracs.setPlaceholderText("Optional, e.g. 15, 35")
        self.edit_extra_fracs.textChanged.connect(self._on_study_settings_changed)
        custom_frac_row.addWidget(self.edit_extra_fracs, stretch=1)
        g_sp.addLayout(custom_frac_row)

        sp_grid = QGridLayout()
        sp_grid.setSpacing(8)
        sp_grid.addWidget(QLabel("Fixed Val Split:"), 0, 0)
        self.spin_val_ratio = QDoubleSpinBox()
        self.spin_val_ratio.setRange(0.0, 0.40)
        self.spin_val_ratio.setSingleStep(0.05)
        self.spin_val_ratio.setDecimals(2)
        self.spin_val_ratio.setValue(0.10)
        self.spin_val_ratio.setToolTip("Held-out validation episodes are fixed and shared across 100%, 75%, 50%, and 25% runs.")
        self.spin_val_ratio.valueChanged.connect(self._on_study_settings_changed)
        sp_grid.addWidget(self.spin_val_ratio, 0, 1)

        sp_grid.addWidget(QLabel("Seeds (comma):"), 0, 2)
        self.edit_seeds = QLineEdit("42")
        self.edit_seeds.setToolTip("Single seed (42) = 8 runs (4 per dataset). Multiple seeds (e.g. 42, 123) add error bars.")
        self.edit_seeds.textChanged.connect(self._on_study_settings_changed)
        sp_grid.addWidget(self.edit_seeds, 0, 3)

        sp_grid.addWidget(QLabel("Subset Mode:"), 1, 0)
        self.combo_subset_mode = QComboBox()
        self.combo_subset_mode.addItem("Nested Random (25% ⊂ 50% ⊂ 75% ⊂ 100%)", "nested_random")
        self.combo_subset_mode.addItem("Chronological First X% (minus fixed val)", "chronological")
        self.combo_subset_mode.currentIndexChanged.connect(self._on_study_settings_changed)
        sp_grid.addWidget(self.combo_subset_mode, 1, 1, 1, 3)
        g_sp.addLayout(sp_grid)

        self.chk_subset_stats = QCheckBox("Recompute normalization stats strictly on active training subset (zero leakage)")
        self.chk_subset_stats.setChecked(True)
        self.chk_subset_stats.setToolTip("Computes state/action mean & std only from each run's active training episodes.")
        g_sp.addWidget(self.chk_subset_stats)
        layout.addWidget(grp_split)

        # Budget & Estimate Box
        grp_est = QGroupBox("QUEUE SUMMARY && RESOURCE ESTIMATE")
        g_est = QVBoxLayout(grp_est)
        self.lbl_budget_summary = QLabel("Calculating queue...")
        self.lbl_budget_summary.setStyleSheet("color: #e2e8f0; font-size: 11px; line-height: 1.4;")
        self.lbl_budget_summary.setWordWrap(True)
        g_est.addWidget(self.lbl_budget_summary)
        layout.addWidget(grp_est)

        layout.addStretch()
        return self._wrap_in_dark_scroll(widget)

    # -------------------------------------------------------------------------
    # Tab 2: Global Hyperparameters
    # -------------------------------------------------------------------------
    def create_hparams_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Policy & Image Mode
        grp_pol = QGroupBox("POLICY && IMAGE MODE (SHARED ACROSS ALL RUNS)")
        g_pol = QGridLayout(grp_pol)
        g_pol.setSpacing(8)
        g_pol.addWidget(QLabel("Policy:"), 0, 0)
        self.combo_policy = QComboBox()
        self.combo_policy.addItem("ACT — Action Chunking with Transformers", "act")
        self.combo_policy.addItem("Diffusion Policy", "diffusion")
        self.combo_policy.addItem("VQ-BeT", "vqbet")
        g_pol.addWidget(self.combo_policy, 0, 1, 1, 3)

        self.chk_grayscale = QCheckBox("Train in Grayscale Mode (1-Ch luminance on GPU)")
        self.chk_grayscale.setChecked(False)
        g_pol.addWidget(self.chk_grayscale, 1, 0, 1, 4)
        layout.addWidget(grp_pol)

        # Optimization Steps & Batching
        grp_steps = QGroupBox("OPTIMIZATION STEPS && BATCHING")
        g_st = QGridLayout(grp_steps)
        g_st.setSpacing(8)

        g_st.addWidget(QLabel("Training Steps:"), 0, 0)
        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(5, 1000000)
        self.spin_steps.setSingleStep(5000)
        self.spin_steps.setValue(100000)
        self.spin_steps.valueChanged.connect(self._on_study_settings_changed)
        g_st.addWidget(self.spin_steps, 0, 1)

        g_st.addWidget(QLabel("Batch Size:"), 0, 2)
        self.spin_batch_size = QSpinBox()
        self.spin_batch_size.setRange(1, 256)
        self.spin_batch_size.setValue(16)
        g_st.addWidget(self.spin_batch_size, 0, 3)

        g_st.addWidget(QLabel("Optimizer:"), 1, 0)
        self.combo_optimizer = QComboBox()
        for opt in AVAILABLE_OPTIMIZERS:
            self.combo_optimizer.addItem(opt)
        g_st.addWidget(self.combo_optimizer, 1, 1)

        g_st.addWidget(QLabel("Warmup Steps:"), 1, 2)
        self.spin_warmup = QSpinBox()
        self.spin_warmup.setRange(0, 50000)
        self.spin_warmup.setSingleStep(250)
        self.spin_warmup.setValue(2000)
        g_st.addWidget(self.spin_warmup, 1, 3)
        layout.addWidget(grp_steps)

        # Learning Rates & Regularization
        grp_lr = QGroupBox("LEARNING RATES && REGULARIZATION")
        g_lr = QGridLayout(grp_lr)
        g_lr.setSpacing(8)

        g_lr.addWidget(QLabel("Policy / Head LR:"), 0, 0)
        self.edit_lr = QLineEdit("8e-5")
        g_lr.addWidget(self.edit_lr, 0, 1)

        g_lr.addWidget(QLabel("Vision Backbone LR:"), 0, 2)
        self.edit_lr_backbone = QLineEdit("2e-5")
        g_lr.addWidget(self.edit_lr_backbone, 0, 3)

        g_lr.addWidget(QLabel("Minimum LR:"), 1, 0)
        self.edit_lr_min = QLineEdit("1e-6")
        g_lr.addWidget(self.edit_lr_min, 1, 1)

        g_lr.addWidget(QLabel("Weight Decay (L2):"), 1, 2)
        self.edit_weight_decay = QLineEdit("1e-4")
        g_lr.addWidget(self.edit_weight_decay, 1, 3)

        g_lr.addWidget(QLabel("Grad Clip Norm:"), 2, 0)
        self.spin_grad_clip = QDoubleSpinBox()
        self.spin_grad_clip.setRange(0.0, 100.0)
        self.spin_grad_clip.setValue(GRAD_CLIP_NORM)
        g_lr.addWidget(self.spin_grad_clip, 2, 1)

        g_lr.addWidget(QLabel("State Noise (rad):"), 2, 2)
        self.spin_state_noise = QDoubleSpinBox()
        self.spin_state_noise.setRange(0.0, 0.200)
        self.spin_state_noise.setDecimals(3)
        self.spin_state_noise.setSingleStep(0.005)
        self.spin_state_noise.setValue(0.030)
        g_lr.addWidget(self.spin_state_noise, 2, 3)
        layout.addWidget(grp_lr)

        # Checkpoints & Evaluation Milestones
        grp_ckpt = QGroupBox("CHECKPOINT SCHEDULE && EVALUATION")
        g_ck = QGridLayout(grp_ckpt)
        g_ck.setSpacing(8)

        g_ck.addWidget(QLabel("Save Snapshot Every:"), 0, 0)
        self.spin_save_freq = QSpinBox()
        self.spin_save_freq.setRange(0, 200000)
        self.spin_save_freq.setSingleStep(5000)
        self.spin_save_freq.setValue(20000)
        self.spin_save_freq.setToolTip("Saves intermediate snapshots in checkpoints/step_XXXXXX/ for shorter-training comparison (0 = final + milestones only).")
        self.spin_save_freq.valueChanged.connect(self._on_study_settings_changed)
        g_ck.addWidget(self.spin_save_freq, 0, 1)

        g_ck.addWidget(QLabel("Eval Val Loss Every:"), 0, 2)
        self.spin_eval_freq = QSpinBox()
        self.spin_eval_freq.setRange(1, 100000)
        self.spin_eval_freq.setSingleStep(500)
        self.spin_eval_freq.setValue(2000)
        g_ck.addWidget(self.spin_eval_freq, 0, 3)

        g_ck.addWidget(QLabel("Extra Milestones:"), 1, 0)
        self.edit_milestones = QLineEdit("")
        self.edit_milestones.setPlaceholderText("Optional, e.g. 10000, 35000, 75000")
        self.edit_milestones.textChanged.connect(self._on_study_settings_changed)
        g_ck.addWidget(self.edit_milestones, 1, 1, 1, 2)

        g_ck.addWidget(QLabel("Log Every:"), 2, 0)
        self.spin_log_freq = QSpinBox()
        self.spin_log_freq.setRange(1, 1000)
        self.spin_log_freq.setValue(100)
        g_ck.addWidget(self.spin_log_freq, 2, 1)
        layout.addWidget(grp_ckpt)

        # Visual Augmentation
        grp_aug = QGroupBox("VISUAL DATA AUGMENTATION (GPU)")
        g_aug = QVBoxLayout(grp_aug)
        g_aug.setSpacing(6)
        self.chk_aug_master = QCheckBox("Enable Visual Data Augmentation (Master Switch)")
        self.chk_aug_master.setChecked(True)
        self.chk_aug_master.setStyleSheet("font-weight: bold; color: #38bdf8;")
        g_aug.addWidget(self.chk_aug_master)

        aug_sub = QWidget()
        aug_sub.setStyleSheet("background-color: transparent;")
        aug_sub_l = QVBoxLayout(aug_sub)
        aug_sub_l.setContentsMargins(16, 2, 4, 2)
        aug_sub_l.setSpacing(4)
        self.chk_aug_color = QCheckBox("Lighting && Color Jitter (±20%)")
        self.chk_aug_color.setChecked(True)
        self.chk_aug_noise = QCheckBox("Sensor Noise / Gaussian Grain")
        self.chk_aug_noise.setChecked(True)
        self.chk_aug_rotation = QCheckBox("Random Rotation (±10°)")
        self.chk_aug_rotation.setChecked(False)
        self.chk_aug_translation = QCheckBox("Random Translation (±8% X/Y)")
        self.chk_aug_translation.setChecked(False)
        self.chk_aug_cutout = QCheckBox("Random Cutout / Occlusions")
        self.chk_aug_cutout.setChecked(False)
        for cb in (self.chk_aug_color, self.chk_aug_noise, self.chk_aug_rotation, self.chk_aug_translation, self.chk_aug_cutout):
            aug_sub_l.addWidget(cb)
        self.chk_aug_master.toggled.connect(aug_sub.setEnabled)
        g_aug.addWidget(aug_sub)
        layout.addWidget(grp_aug)

        # Hardware & ACT Horizon
        grp_act = QGroupBox("HARDWARE && ACT HORIZON / ENSEMBLING")
        g_act = QGridLayout(grp_act)
        g_act.setSpacing(8)

        g_act.addWidget(QLabel("Compute Device:"), 0, 0)
        self.combo_device = QComboBox()
        if torch.cuda.is_available():
            self.combo_device.addItem(f"CUDA:0 ({torch.cuda.get_device_name(0)})", "cuda")
        self.combo_device.addItem("CPU (Safe fallback)", "cpu")
        g_act.addWidget(self.combo_device, 0, 1, 1, 3)

        g_act.addWidget(QLabel("Workers:"), 1, 0)
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(0, 16)
        self.spin_workers.setValue(6)
        g_act.addWidget(self.spin_workers, 1, 1)

        g_act.addWidget(QLabel("Chunk Size:"), 1, 2)
        self.spin_chunk_size = QSpinBox()
        self.spin_chunk_size.setRange(10, 300)
        self.spin_chunk_size.setValue(DEFAULT_CHUNK_SIZE)
        g_act.addWidget(self.spin_chunk_size, 1, 3)

        self.chk_temporal_ensemble = QCheckBox("Enable Temporal Ensembling (Smooth 30 Hz Blend)")
        self.chk_temporal_ensemble.setChecked(True)
        self.chk_temporal_ensemble.setStyleSheet("font-weight: bold; color: #38bdf8;")
        g_act.addWidget(self.chk_temporal_ensemble, 2, 0, 1, 4)

        g_act.addWidget(QLabel("Ensemble Coeff (m):"), 3, 0)
        self.spin_temporal_coeff = QDoubleSpinBox()
        self.spin_temporal_coeff.setRange(0.001, 0.200)
        self.spin_temporal_coeff.setSingleStep(0.005)
        self.spin_temporal_coeff.setDecimals(3)
        self.spin_temporal_coeff.setValue(0.015)
        g_act.addWidget(self.spin_temporal_coeff, 3, 1)

        g_act.addWidget(QLabel("Action Steps:"), 3, 2)
        self.spin_n_action_steps = QSpinBox()
        self.spin_n_action_steps.setRange(1, 100)
        self.spin_n_action_steps.setValue(15)
        self.spin_n_action_steps.setEnabled(False)
        self.chk_temporal_ensemble.toggled.connect(lambda on: self.spin_n_action_steps.setEnabled(not on))
        self.chk_temporal_ensemble.toggled.connect(lambda on: self.spin_temporal_coeff.setEnabled(on))
        g_act.addWidget(self.spin_n_action_steps, 3, 3)

        g_act.addWidget(QLabel("KL Weight:"), 4, 0)
        self.spin_kl_weight = QDoubleSpinBox()
        self.spin_kl_weight.setRange(0.1, 100.0)
        self.spin_kl_weight.setValue(10.0)
        g_act.addWidget(self.spin_kl_weight, 4, 1)

        g_act.addWidget(QLabel("Dropout:"), 4, 2)
        self.spin_dropout = QDoubleSpinBox()
        self.spin_dropout.setRange(0.0, 0.5)
        self.spin_dropout.setSingleStep(0.05)
        self.spin_dropout.setValue(0.10)
        g_act.addWidget(self.spin_dropout, 4, 3)
        layout.addWidget(grp_act)

        layout.addStretch()
        return self._wrap_in_dark_scroll(widget)

    # -------------------------------------------------------------------------
    # Tab 3: Interactive Run Queue
    # -------------------------------------------------------------------------
    def create_queue_tab(self) -> QWidget:
        widget = QWidget()
        widget.setObjectName("tabScrollContent")
        widget.setStyleSheet("QWidget#tabScrollContent { background-color: #0f172a; }")
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        ctrl_row = QHBoxLayout()
        btn_rebuild = QPushButton("🔄 Rebuild Queue")
        btn_rebuild.setToolTip("Regenerate run matrix from Tab 1 & Tab 2 settings")
        btn_rebuild.clicked.connect(self.rebuild_queue_from_ui)
        ctrl_row.addWidget(btn_rebuild)

        btn_up = QPushButton("▲ Up")
        btn_up.clicked.connect(lambda: self._move_selected_run(-1))
        ctrl_row.addWidget(btn_up)

        btn_down = QPushButton("▼ Down")
        btn_down.clicked.connect(lambda: self._move_selected_run(1))
        ctrl_row.addWidget(btn_down)

        btn_reset_failed = QPushButton("↺ Retry Non-Done")
        btn_reset_failed.setToolTip("Reset FAILED / ABORTED / SKIPPED runs back to PENDING so Resume runs them")
        btn_reset_failed.clicked.connect(self.reset_unfinished_runs)
        ctrl_row.addWidget(btn_reset_failed)
        ctrl_row.addStretch()
        layout.addLayout(ctrl_row)

        self.tbl_queue = QTableWidget(0, 9)
        self.tbl_queue.setHorizontalHeaderLabels([
            "On", "Run ID", "Dataset", "Frac", "Seed", "Train/Val", "Status", "Best Val", "MAE°"
        ])
        self.tbl_queue.setAlternatingRowColors(True)
        self.tbl_queue.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_queue.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tbl_queue.verticalHeader().setVisible(False)
        hdr = self.tbl_queue.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in range(2, 9):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_queue.itemChanged.connect(self._on_queue_table_item_changed)
        layout.addWidget(self.tbl_queue, stretch=1)

        self.lbl_queue_hint = QLabel("Uncheck any row to skip it, or reorder runs with Up/Down before starting.")
        self.lbl_queue_hint.setStyleSheet("color: #94a3b8; font-size: 11px;")
        layout.addWidget(self.lbl_queue_hint)
        return widget

    # -------------------------------------------------------------------------
    # Right Panel: Action Bar & KPI Card
    # -------------------------------------------------------------------------
    def create_action_bar(self) -> QWidget:
        bar = QFrame()
        bar.setStyleSheet("background-color: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 6px;")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.btn_start = QPushButton("▶  START SUITE")
        self.btn_start.setStyleSheet("""
            QPushButton {
                background-color: #16a34a; color: #ffffff; font-size: 13px; font-weight: bold;
                border-radius: 6px; padding: 9px 18px; border: 1px solid #22c55e;
            }
            QPushButton:hover { background-color: #15803d; }
            QPushButton:disabled { background-color: #14532d; color: #86efac; border-color: #166534; }
        """)
        self.btn_start.clicked.connect(self.on_start_or_stop_clicked)
        layout.addWidget(self.btn_start)

        self.btn_pause = QPushButton("⏸ Pause After Run")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.on_pause_after_current)
        layout.addWidget(self.btn_pause)

        self.btn_skip = QPushButton("⏭ Skip Run")
        self.btn_skip.setEnabled(False)
        self.btn_skip.clicked.connect(self.on_skip_current)
        layout.addWidget(self.btn_skip)

        self.btn_export = QPushButton("📊 Export CSV && Plots")
        self.btn_export.setStyleSheet("""
            QPushButton {
                background-color: #0284c7; color: #ffffff; font-weight: bold;
                padding: 8px 12px; border-radius: 6px; border: 1px solid #38bdf8;
            }
            QPushButton:hover { background-color: #0369a1; }
        """)
        self.btn_export.clicked.connect(self.on_export_results)
        layout.addWidget(self.btn_export)

        self.btn_tester = QPushButton("🚀 GUI Tester")
        self.btn_tester.setStyleSheet("""
            QPushButton {
                background-color: #0f766e; color: #ffffff; font-weight: bold;
                padding: 8px 12px; border-radius: 6px; border: 1px solid #14b8a6;
            }
            QPushButton:hover { background-color: #115e59; }
        """)
        self.btn_tester.clicked.connect(self.on_launch_gui_tester)
        layout.addWidget(self.btn_tester)

        btn_folder = QPushButton("📁")
        btn_folder.setToolTip("Open study folder in file manager")
        btn_folder.clicked.connect(self.on_open_study_folder)
        layout.addWidget(btn_folder)
        layout.addStretch()
        return bar

    def create_kpi_card(self) -> QWidget:
        card = QFrame()
        card.setStyleSheet("background-color: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 10px;")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        top = QHBoxLayout()
        self.lbl_suite_progress = QLabel("Suite: 0 / 8 runs complete")
        self.lbl_suite_progress.setStyleSheet("font-weight: bold; color: #f8fafc; font-size: 13px;")
        top.addWidget(self.lbl_suite_progress)
        top.addStretch()
        self.lbl_active_run = QLabel("Active: —")
        self.lbl_active_run.setStyleSheet("color: #38bdf8; font-weight: bold;")
        top.addWidget(self.lbl_active_run)
        self.lbl_status_badge = QLabel("IDLE")
        self.lbl_status_badge.setStyleSheet("background-color: #334155; color: #e2e8f0; font-weight: bold; font-size: 11px; padding: 2px 10px; border-radius: 10px;")
        top.addWidget(self.lbl_status_badge)
        layout.addLayout(top)

        self.progress_suite = QProgressBar()
        self.progress_suite.setRange(0, 100)
        self.progress_suite.setValue(0)
        self.progress_suite.setFormat("Suite Overall: %p%")
        self.progress_suite.setFixedHeight(18)
        layout.addWidget(self.progress_suite)

        self.progress_run = QProgressBar()
        self.progress_run.setRange(0, 100)
        self.progress_run.setValue(0)
        self.progress_run.setFormat("Active Run: %p%")
        self.progress_run.setFixedHeight(16)
        layout.addWidget(self.progress_run)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)

        def _make_kpi(title: str, color: str):
            box = QFrame()
            box.setStyleSheet("background-color: #111827; border: 1px solid #1e293b; border-radius: 6px; padding: 6px;")
            vl = QVBoxLayout(box)
            vl.setContentsMargins(6, 4, 6, 4)
            vl.setSpacing(2)
            t = QLabel(title)
            t.setStyleSheet("font-size: 10px; color: #94a3b8; font-weight: bold;")
            v = QLabel("--")
            v.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {color}; font-family: monospace;")
            vl.addWidget(t)
            vl.addWidget(v)
            kpi_row.addWidget(box, stretch=1)
            return v

        self.kpi_train_loss = _make_kpi("TRAIN LOSS", "#38bdf8")
        self.kpi_val_loss = _make_kpi("VAL LOSS", "#f59e0b")
        self.kpi_joint_mae = _make_kpi("JOINT MAE", "#22c55e")
        self.kpi_speed = _make_kpi("SPEED / ETA", "#e2e8f0")
        layout.addLayout(kpi_row)
        return card

    # -------------------------------------------------------------------------
    # Dataset Scanning, Plan Building & Queue Table
    # -------------------------------------------------------------------------
    def rescan_datasets(self):
        self.dataset_meta_cache.clear()
        found: List[Path] = []
        if self.datasets_dir.exists():
            for d in sorted(self.datasets_dir.iterdir()):
                if d.is_dir() and (d / "meta" / "info.json").exists():
                    found.append(d)

        prev_a = self.combo_ds_a.currentData()
        prev_b = self.combo_ds_b.currentData()

        for combo in (self.combo_ds_a, self.combo_ds_b):
            combo.blockSignals(True)
            combo.clear()
            for p in found:
                combo.addItem(f"📁 {p.name}", str(p))
            combo.blockSignals(False)

        # Smart auto-selection: Dataset A -> with_referenc / ref; Dataset B -> no_ref
        idx_a = self.combo_ds_a.findData(prev_a) if prev_a else -1
        idx_b = self.combo_ds_b.findData(prev_b) if prev_b else -1
        if idx_a < 0 and found:
            for i, p in enumerate(found):
                n = p.name.lower()
                if "with_ref" in n or ("ref" in n and "no_ref" not in n):
                    idx_a = i
                    break
            if idx_a < 0:
                idx_a = 0
        if idx_b < 0 and len(found) >= 2:
            for i, p in enumerate(found):
                if i != idx_a and "no_ref" in p.name.lower():
                    idx_b = i
                    break
            if idx_b < 0:
                idx_b = 1 if idx_a == 0 else 0

        if idx_a >= 0:
            self.combo_ds_a.setCurrentIndex(idx_a)
        if idx_b >= 0:
            self.combo_ds_b.setCurrentIndex(idx_b)

        self._inspect_selected_datasets()
        self.rebuild_queue_from_ui()

    def _inspect_one_dataset(self, ds_path_str: Optional[str]) -> Optional[Dict[str, Any]]:
        if not ds_path_str:
            return None
        p = Path(ds_path_str)
        if not p.exists():
            return None
        if str(p) in self.dataset_meta_cache:
            return self.dataset_meta_cache[str(p)]
        info = json.loads((p / "meta" / "info.json").read_text(encoding="utf-8"))
        rep = validate_lerobot_dataset(p, check_data_files=False)
        ws_shape = info.get("features", {}).get("observation.images.workspace", {}).get("shape", [480, 640, 3])
        has_wrist = "observation.images.wrist" in info.get("features", {})
        meta = {
            "path": str(p),
            "name": p.name,
            "total_episodes": int(info.get("total_episodes", 0)),
            "total_frames": int(info.get("total_frames", 0)),
            "fps": int(info.get("fps", 30)),
            "res": f"{ws_shape[1]}x{ws_shape[0]}" if len(ws_shape) >= 2 else "unknown",
            "dual_cam": has_wrist,
            "integrity_ok": rep.ok,
            "integrity_summary": rep.summary(),
        }
        self.dataset_meta_cache[str(p)] = meta
        return meta

    def _inspect_selected_datasets(self):
        meta_a = self._inspect_one_dataset(self.combo_ds_a.currentData())
        if meta_a:
            badge = "✔ OK" if meta_a["integrity_ok"] else "✖ INTEGRITY ERROR"
            color = "#4ade80" if meta_a["integrity_ok"] else "#f87171"
            self.lbl_meta_a.setStyleSheet(f"color: {color}; font-size: 11px; padding-left: 8px;")
            self.lbl_meta_a.setText(
                f"{badge} | {meta_a['total_episodes']} eps | {meta_a['total_frames']:,} frames | "
                f"{meta_a['res']} {'2-Cam' if meta_a['dual_cam'] else '1-Cam'} @ {meta_a['fps']} FPS"
            )
        else:
            self.lbl_meta_a.setText("No dataset selected.")

        use_b = self.chk_enable_ds_b.isChecked()
        self.combo_ds_b.setEnabled(use_b)
        self.edit_label_b.setEnabled(use_b)
        if use_b:
            meta_b = self._inspect_one_dataset(self.combo_ds_b.currentData())
            if meta_b:
                badge = "✔ OK" if meta_b["integrity_ok"] else "✖ INTEGRITY ERROR"
                color = "#4ade80" if meta_b["integrity_ok"] else "#f87171"
                self.lbl_meta_b.setStyleSheet(f"color: {color}; font-size: 11px; padding-left: 8px;")
                self.lbl_meta_b.setText(
                    f"{badge} | {meta_b['total_episodes']} eps | {meta_b['total_frames']:,} frames | "
                    f"{meta_b['res']} {'2-Cam' if meta_b['dual_cam'] else '1-Cam'} @ {meta_b['fps']} FPS"
                )
            else:
                self.lbl_meta_b.setText("No Dataset B selected.")
        else:
            self.lbl_meta_b.setStyleSheet("color: #64748b; font-size: 11px; padding-left: 8px;")
            self.lbl_meta_b.setText("Dataset B disabled (single-dataset scaling sweep).")

    def _on_dataset_changed(self):
        self._inspect_selected_datasets()
        if not self.is_running:
            self.rebuild_queue_from_ui()

    def _on_study_settings_changed(self):
        study_name = self.edit_study_name.text().strip() or "benchmark_study"
        study_dir = self.experiments_dir / study_name
        self.lbl_study_path.setText(f"Output: {study_dir}")
        if not self.is_running and self.loaded_existing_study_dir is None:
            self.rebuild_queue_from_ui()
        else:
            self._update_budget_estimate()

    def _collect_fractions(self) -> List[float]:
        fracs: List[float] = []
        for cb, val in [
            (self.chk_frac_100, 1.00),
            (self.chk_frac_75, 0.75),
            (self.chk_frac_50, 0.50),
            (self.chk_frac_25, 0.25),
            (self.chk_frac_10, 0.10),
        ]:
            if cb.isChecked():
                fracs.append(val)
        extra = self.edit_extra_fracs.text().strip()
        if extra:
            try:
                fracs.extend(parse_fractions_text(extra))
            except ValueError:
                pass
        return sorted(set(fracs), reverse=True)

    def _collect_seeds(self) -> List[int]:
        try:
            seeds = parse_int_list_text(self.edit_seeds.text())
            return seeds if seeds else [42]
        except ValueError:
            return [42]

    def _collect_global_hparams(self) -> Dict[str, Any]:
        use_te = self.chk_temporal_ensemble.isChecked()
        milestones = []
        if self.edit_milestones.text().strip():
            try:
                milestones = parse_int_list_text(self.edit_milestones.text())
            except ValueError:
                milestones = []
        return {
            "policy_name": self.combo_policy.currentData() or "act",
            "optimizer_name": self.combo_optimizer.currentText(),
            "training_steps": int(self.spin_steps.value()),
            "batch_size": int(self.spin_batch_size.value()),
            "learning_rate": float(self.edit_lr.text().strip() or "8e-5"),
            "lr_backbone": float(self.edit_lr_backbone.text().strip() or "2e-5"),
            "lr_min": float(self.edit_lr_min.text().strip() or "1e-6"),
            "warmup_steps": int(self.spin_warmup.value()),
            "weight_decay": float(self.edit_weight_decay.text().strip() or "1e-4"),
            "grad_clip_norm": float(self.spin_grad_clip.value()),
            "state_noise_std": float(self.spin_state_noise.value()),
            "use_augmentation": self.chk_aug_master.isChecked(),
            "aug_rotation": self.chk_aug_rotation.isChecked(),
            "aug_translation": self.chk_aug_translation.isChecked(),
            "aug_color": self.chk_aug_color.isChecked(),
            "aug_cutout": self.chk_aug_cutout.isChecked(),
            "aug_noise": self.chk_aug_noise.isChecked(),
            "save_checkpoint_freq": int(self.spin_save_freq.value()),
            "checkpoint_milestones": milestones,
            "log_freq": int(self.spin_log_freq.value()),
            "eval_freq": int(self.spin_eval_freq.value()),
            "val_split_ratio": float(self.spin_val_ratio.value()),
            "device": self.combo_device.currentData() or "cuda",
            "num_workers": int(self.spin_workers.value()),
            "chunk_size": int(self.spin_chunk_size.value()),
            "n_action_steps": 1 if use_te else int(self.spin_n_action_steps.value()),
            "temporal_ensemble_coeff": float(self.spin_temporal_coeff.value()) if use_te else None,
            "kl_weight": float(self.spin_kl_weight.value()),
            "dropout": float(self.spin_dropout.value()),
            "grayscale": self.chk_grayscale.isChecked(),
        }

    def rebuild_queue_from_ui(self):
        if self.is_running:
            return
        self.loaded_existing_study_dir = None
        study_name = self.edit_study_name.text().strip() or "benchmark_study"
        study_dir = self.experiments_dir / study_name
        self.lbl_study_path.setText(f"Output: {study_dir}")

        datasets_cfg: List[Dict[str, Any]] = []
        meta_a = self._inspect_one_dataset(self.combo_ds_a.currentData())
        if meta_a:
            datasets_cfg.append({
                "label": self.edit_label_a.text().strip() or "dataset_a",
                "path": meta_a["path"],
                "total_episodes": meta_a["total_episodes"],
                "total_frames": meta_a["total_frames"],
            })
        if self.chk_enable_ds_b.isChecked():
            meta_b = self._inspect_one_dataset(self.combo_ds_b.currentData())
            if meta_b:
                lbl_b = self.edit_label_b.text().strip() or "dataset_b"
                if datasets_cfg and lbl_b == datasets_cfg[0]["label"]:
                    lbl_b = f"{lbl_b}_b"
                datasets_cfg.append({
                    "label": lbl_b,
                    "path": meta_b["path"],
                    "total_episodes": meta_b["total_episodes"],
                    "total_frames": meta_b["total_frames"],
                })

        fracs = self._collect_fractions()
        seeds = self._collect_seeds()
        if not datasets_cfg or not fracs:
            self.current_runs = []
            self._populate_queue_table()
            self._update_budget_estimate()
            return

        try:
            hparams = self._collect_global_hparams()
        except ValueError:
            return

        cfg, manifest, runs = build_study_plan(
            study_name=study_name,
            study_dir=study_dir,
            datasets_cfg=datasets_cfg,
            fractions=fracs,
            seeds=seeds,
            val_ratio=float(self.spin_val_ratio.value()),
            subset_mode=self.combo_subset_mode.currentData() or "nested_random",
            subset_only_stats=self.chk_subset_stats.isChecked(),
            global_hparams=hparams,
        )
        self.current_study_config = cfg
        self.current_split_manifest = manifest
        self.current_runs = runs
        self._populate_queue_table()
        self._update_budget_estimate()

    def _populate_queue_table(self):
        self.tbl_queue.blockSignals(True)
        self.tbl_queue.setRowCount(len(self.current_runs))
        for row_i, r in enumerate(self.current_runs):
            chk_item = QTableWidgetItem()
            chk_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            chk_item.setCheckState(Qt.CheckState.Checked if r.get("enabled", True) else Qt.CheckState.Unchecked)
            self.tbl_queue.setItem(row_i, 0, chk_item)

            vals = [
                r["run_id"],
                r["dataset_label"],
                f"{int(round(r['fraction'] * 100))}%",
                str(r["seed"]),
                f"{r['n_train_episodes']}/{r['n_val_episodes']}",
                r.get("status", "PENDING"),
                f"{r['best_val_loss']:.4f}" if r.get("best_val_loss") is not None else "--",
                f"{r['best_val_joint_mae_deg']:.2f}°" if r.get("best_val_joint_mae_deg") is not None else "--",
            ]
            for col_i, text in enumerate(vals, start=1):
                it = QTableWidgetItem(text)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col_i == 6:
                    st = text
                    col_map = {
                        "DONE": "#4ade80",
                        "RUNNING": "#38bdf8",
                        "PENDING": "#94a3b8",
                        "SKIPPED": "#f59e0b",
                        "ABORTED": "#fb923c",
                        "FAILED": "#f87171",
                    }
                    it.setForeground(QColor(col_map.get(st, "#e2e8f0")))
                self.tbl_queue.setItem(row_i, col_i, it)
        self.tbl_queue.blockSignals(False)
        self._refresh_suite_progress_labels()

    def _on_queue_table_item_changed(self, item: QTableWidgetItem):
        if item.column() == 0 and 0 <= item.row() < len(self.current_runs):
            self.current_runs[item.row()]["enabled"] = (item.checkState() == Qt.CheckState.Checked)
            self._update_budget_estimate()
            self._refresh_suite_progress_labels()

    def _move_selected_run(self, delta: int):
        if self.is_running:
            return
        row = self.tbl_queue.currentRow()
        new_row = row + delta
        if row < 0 or new_row < 0 or new_row >= len(self.current_runs):
            return
        self.current_runs[row], self.current_runs[new_row] = self.current_runs[new_row], self.current_runs[row]
        self._populate_queue_table()
        self.tbl_queue.selectRow(new_row)

    def reset_unfinished_runs(self):
        if self.is_running:
            return
        count = 0
        for r in self.current_runs:
            if r.get("status") in ("FAILED", "ABORTED", "SKIPPED"):
                r["status"] = "PENDING"
                r["error"] = None
                count += 1
        self._populate_queue_table()
        if count > 0:
            self.status_bar.showMessage(f"Reset {count} unfinished run(s) back to PENDING.", 4000)

    def _update_budget_estimate(self):
        enabled_runs = [r for r in self.current_runs if r.get("enabled", True) and r.get("status") != "DONE"]
        total_enabled = [r for r in self.current_runs if r.get("enabled", True)]
        steps = int(self.spin_steps.value())
        save_freq = int(self.spin_save_freq.value())
        extra_ms = []
        try:
            extra_ms = parse_int_list_text(self.edit_milestones.text())
        except ValueError:
            pass
        snap_steps = set(extra_ms)
        if save_freq > 0:
            snap_steps.update(range(save_freq, steps + 1, save_freq))
        snap_steps.add(steps)
        # best_checkpoint + checkpoint + periodic snapshots (~210 MB each for ACT)
        ckpts_per_run = len(snap_steps) + 2
        est_disk_gb = len(enabled_runs) * ckpts_per_run * 0.21
        # Measured RTX 5080 speed ~4.8 steps/s @ 640x480 dual RGB batch=16
        est_hours = (len(enabled_runs) * steps) / (4.8 * 3600.0)

        split_lines = []
        if self.current_split_manifest:
            for ds_lbl, ds_info in self.current_split_manifest.get("datasets", {}).items():
                parts = [
                    f"{k.replace('pct', '%')}={v['n_train_episodes']}ep"
                    for k, v in ds_info.get("fractions", {}).items()
                ]
                split_lines.append(
                    f"• <b>{ds_lbl}</b>: {', '.join(parts)} | fixed val={len(ds_info.get('val_episodes', []))}ep"
                )

        summary_html = (
            f"<b>Queued Runs:</b> {len(total_enabled)} total ({len(enabled_runs)} remaining)<br>"
            f"<b>Est. GPU Time (@ ~4.8 st/s):</b> ~{est_hours:.1f} hours ({steps:,} steps/run)<br>"
            f"<b>Est. Disk Space:</b> ~{est_disk_gb:.1f} GB ({ckpts_per_run} checkpoints/run)<br>"
            + "<br>".join(split_lines)
        )
        self.lbl_budget_summary.setText(summary_html)

    def _refresh_suite_progress_labels(self):
        enabled = [r for r in self.current_runs if r.get("enabled", True)]
        done = [r for r in enabled if r.get("status") == "DONE"]
        tot = max(1, len(enabled))
        pct = int(round(100.0 * len(done) / tot)) if enabled else 0
        self.lbl_suite_progress.setText(f"Suite: {len(done)} / {len(enabled)} runs complete")
        self.progress_suite.setValue(pct)

    # -------------------------------------------------------------------------
    # Load / Resume Existing Study
    # -------------------------------------------------------------------------
    def on_load_existing_study(self):
        if self.is_running:
            QMessageBox.warning(self, "Suite Running", "Stop or pause the active suite before loading another study.")
            return
        start_dir = str(self.experiments_dir) if self.experiments_dir.exists() else str(self.project_root)
        folder = QFileDialog.getExistingDirectory(self, "Select Existing Study Folder", start_dir)
        if not folder:
            return
        p = Path(folder)
        if not (p / "study_config.json").exists() or not (p / "study_state.json").exists():
            QMessageBox.warning(self, "Invalid Study Folder", f"Missing study_config.json or study_state.json in:\n{p}")
            return
        try:
            cfg, manifest, runs = load_study_files(p)
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", f"Could not load study:\n{exc}")
            return

        self.loaded_existing_study_dir = p
        self.current_study_config = cfg
        self.current_split_manifest = manifest
        self.current_runs = runs

        self.edit_study_name.blockSignals(True)
        self.edit_study_name.setText(cfg.get("study_name", p.name))
        self.edit_study_name.blockSignals(False)
        self.lbl_study_path.setText(f"Loaded Study: {p}")

        hp = cfg.get("global_hparams", {})
        if "training_steps" in hp:
            self.spin_steps.setValue(int(hp["training_steps"]))
        if "batch_size" in hp:
            self.spin_batch_size.setValue(int(hp["batch_size"]))
        if "save_checkpoint_freq" in hp:
            self.spin_save_freq.setValue(int(hp["save_checkpoint_freq"]))
        if "eval_freq" in hp:
            self.spin_eval_freq.setValue(int(hp["eval_freq"]))

        self._populate_queue_table()
        self._update_budget_estimate()
        chart = p / "exports" / "live_comparison.png"
        if chart.exists():
            self.plot_widget.set_image(chart)
        self.tabs.setCurrentIndex(2)
        self.status_bar.showMessage(f"Loaded study '{p.name}' ({len(runs)} runs). Click Start Suite to resume pending runs.", 6000)

    # -------------------------------------------------------------------------
    # Suite Execution Controls
    # -------------------------------------------------------------------------
    def on_start_or_stop_clicked(self):
        if self.is_running:
            confirm = QMessageBox.question(
                self,
                "Stop Benchmark Suite",
                "Abort the active training run and stop the experiment queue?\n"
                "(Completed runs and study_state.json are preserved so you can resume later.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if confirm == QMessageBox.StandardButton.Yes and self.suite_worker:
                self.suite_worker.request_abort_all()
                self.btn_start.setEnabled(False)
                self.status_bar.showMessage("Aborting active run and stopping suite...")
            return

        if not LEROBOT_AVAILABLE:
            QMessageBox.critical(self, "LeRobot Missing", f"LeRobot is unavailable:\n{LEROBOT_IMPORT_ERROR}")
            return

        if not self.current_runs:
            QMessageBox.warning(self, "Empty Queue", "Select at least one valid dataset and one data fraction.")
            return

        pending = [r for r in self.current_runs if r.get("enabled", True) and r.get("status") != "DONE"]
        if not pending:
            QMessageBox.information(self, "All Done", "All enabled runs in this study are already marked DONE.")
            return

        # Pre-flight integrity check on every unique dataset in the queue
        for ds_p in sorted(set(r["dataset_path"] for r in pending)):
            rep = validate_lerobot_dataset(ds_p, check_data_files=True)
            if not rep.ok:
                QMessageBox.critical(
                    self,
                    "Dataset Integrity Error",
                    f"Dataset failed pre-flight integrity check:\n{ds_p}\n\n{rep.summary()}\n\n"
                    f"Run `python dataset_utils.py \"{ds_p}\" --repair` before training.",
                )
                return

        # Refresh global hyperparams into study_config before starting
        try:
            global_hp = self._collect_global_hparams()
        except ValueError as err:
            QMessageBox.warning(self, "Invalid Hyperparameter", f"Please check numeric fields on Tab 2:\n{err}")
            return

        study_dir = (
            self.loaded_existing_study_dir
            if self.loaded_existing_study_dir is not None
            else (self.experiments_dir / (self.edit_study_name.text().strip() or "benchmark_study"))
        )
        assert self.current_study_config is not None and self.current_split_manifest is not None
        self.current_study_config["global_hparams"] = global_hp
        self.current_study_config["subset_only_stats"] = self.chk_subset_stats.isChecked()
        for r in self.current_runs:
            if r.get("status") != "DONE":
                r["total_steps"] = int(global_hp["training_steps"])

        save_study_files(study_dir, self.current_study_config, self.current_split_manifest, self.current_runs)
        self.loaded_existing_study_dir = study_dir

        self.is_running = True
        self.btn_start.setText("⏹  STOP SUITE")
        self.btn_start.setStyleSheet("""
            QPushButton {
                background-color: #dc2626; color: #ffffff; font-size: 13px; font-weight: bold;
                border-radius: 6px; padding: 9px 18px; border: 1px solid #ef4444;
            }
            QPushButton:hover { background-color: #b91c1c; }
        """)
        self.btn_pause.setEnabled(True)
        self.btn_skip.setEnabled(True)
        self.lbl_status_badge.setText("RUNNING")
        self.lbl_status_badge.setStyleSheet("background-color: #0284c7; color: #ffffff; font-weight: bold; font-size: 11px; padding: 2px 10px; border-radius: 10px;")

        self.suite_worker = ExperimentSuiteWorker(
            study_dir=study_dir,
            study_config=self.current_study_config,
            runs=self.current_runs,
            parent=self,
        )
        self.suite_worker.run_started.connect(self.on_worker_run_started)
        self.suite_worker.step_progress.connect(self.on_worker_step_progress)
        self.suite_worker.run_finished.connect(self.on_worker_run_finished)
        self.suite_worker.chart_updated.connect(self.plot_widget.set_image)
        self.suite_worker.suite_finished.connect(self.on_worker_suite_finished)
        self.suite_worker.start()

    def on_pause_after_current(self):
        if self.suite_worker:
            self.suite_worker.request_pause_after_current()
            self.btn_pause.setEnabled(False)
            self.lbl_status_badge.setText("PAUSING AFTER RUN")
            self.lbl_status_badge.setStyleSheet("background-color: #b45309; color: #ffffff; font-weight: bold; font-size: 11px; padding: 2px 10px; border-radius: 10px;")
            self.status_bar.showMessage("Suite will pause cleanly after the current run completes.")

    def on_skip_current(self):
        if self.suite_worker:
            self.suite_worker.request_skip_current()
            self.status_bar.showMessage("Skipping active run and advancing to next queued model...")

    @pyqtSlot(int, dict)
    def on_worker_run_started(self, idx: int, run_spec: dict):
        self.active_run_idx = idx
        self.current_runs[idx] = run_spec
        self._populate_queue_table()
        self.tbl_queue.selectRow(idx)
        self.lbl_active_run.setText(f"Active: {run_spec['run_id']}")
        self.progress_run.setValue(0)
        self.progress_run.setFormat(f"{run_spec['run_id']}: 0%")
        self.kpi_train_loss.setText("--")
        self.kpi_val_loss.setText("--")
        self.kpi_joint_mae.setText("--")
        self.kpi_speed.setText("--")

    @pyqtSlot(int, dict)
    def on_worker_step_progress(self, idx: int, metrics: dict):
        step = int(metrics.get("step", 0))
        tot = max(1, int(metrics.get("total_steps", 1)))
        pct = int(round(100.0 * step / tot))
        self.progress_run.setValue(pct)
        self.progress_run.setFormat(f"{self.current_runs[idx]['run_id']}: {step:,} / {tot:,} ({pct}%)")

        if metrics.get("train_loss") is not None:
            self.kpi_train_loss.setText(f"{metrics['train_loss']:.4f}")
        if metrics.get("val_loss") is not None:
            v = float(metrics["val_loss"])
            self.kpi_val_loss.setText(f"{v:.4f}")
            cur_best = self.current_runs[idx].get("best_val_loss")
            if cur_best is None or v < float(cur_best):
                self.current_runs[idx]["best_val_loss"] = v
                if metrics.get("val_joint_mae_deg") is not None:
                    self.current_runs[idx]["best_val_joint_mae_deg"] = float(metrics["val_joint_mae_deg"])
                self._populate_queue_table()
        if metrics.get("val_joint_mae_deg") is not None:
            self.kpi_joint_mae.setText(f"{metrics['val_joint_mae_deg']:.2f}°")
        sps = float(metrics.get("steps_per_sec", 0.0))
        eta_s = int(metrics.get("eta_sec", 0.0))
        self.kpi_speed.setText(f"{sps:.1f} st/s | {str(datetime.timedelta(seconds=eta_s))}")

    @pyqtSlot(int, dict)
    def on_worker_run_finished(self, idx: int, run_spec: dict):
        self.current_runs[idx] = run_spec
        self._populate_queue_table()
        self._refresh_suite_progress_labels()

    @pyqtSlot(str, dict)
    def on_worker_suite_finished(self, status: str, export_info: dict):
        self.is_running = False
        self.active_run_idx = -1
        self.btn_start.setEnabled(True)
        self.btn_start.setText("▶  START / RESUME SUITE")
        self.btn_start.setStyleSheet("""
            QPushButton {
                background-color: #16a34a; color: #ffffff; font-size: 13px; font-weight: bold;
                border-radius: 6px; padding: 9px 18px; border: 1px solid #22c55e;
            }
            QPushButton:hover { background-color: #15803d; }
        """)
        self.btn_pause.setEnabled(False)
        self.btn_skip.setEnabled(False)
        self.lbl_active_run.setText("Active: —")

        badge_colors = {
            "COMPLETED": ("#15803d", "COMPLETED"),
            "PAUSED": ("#b45309", "PAUSED"),
            "ABORTED": ("#991b1b", "ABORTED"),
        }
        bg, txt = badge_colors.get(status, ("#334155", status))
        self.lbl_status_badge.setText(txt)
        self.lbl_status_badge.setStyleSheet(f"background-color: {bg}; color: #ffffff; font-weight: bold; font-size: 11px; padding: 2px 10px; border-radius: 10px;")
        self._refresh_suite_progress_labels()
        self.status_bar.showMessage(f"Experiment suite {status}. Exports saved to {export_info.get('exports_dir', '')}", 8000)

    # -------------------------------------------------------------------------
    # Exports, Tools & Telemetry
    # -------------------------------------------------------------------------
    def on_export_results(self):
        study_dir = (
            self.loaded_existing_study_dir
            if self.loaded_existing_study_dir is not None
            else (self.experiments_dir / (self.edit_study_name.text().strip() or "benchmark_study"))
        )
        if not (study_dir / "study_config.json").exists():
            QMessageBox.information(self, "No Study Data Yet", f"No saved study found yet at:\n{study_dir}")
            return
        try:
            info = export_study_results(study_dir)
            if info.get("live_chart"):
                self.plot_widget.set_image(info["live_chart"])
            QMessageBox.information(
                self,
                "Paper Exports Ready",
                f"Exported benchmark results to:\n{info['exports_dir']}\n\n"
                f"• summary_table.csv ({info['num_summary_rows']} runs)\n"
                f"• all_curves.csv ({info['num_curve_rows']} data points)\n"
                f"• checkpoint_index.csv ({info['num_checkpoints']} checkpoints)\n"
                f"• Publication plots (PNG + SVG): {len(info['plots'])} files",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not export study results:\n{exc}")

    def on_launch_gui_tester(self):
        tester = self.project_root / "gui" / "gui_tester.py"
        if tester.exists():
            subprocess.Popen([sys.executable, str(tester)])

    def on_open_study_folder(self):
        study_dir = (
            self.loaded_existing_study_dir
            if self.loaded_existing_study_dir is not None
            else (self.experiments_dir / (self.edit_study_name.text().strip() or "benchmark_study"))
        )
        study_dir.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["xdg-open", str(study_dir)])

    @pyqtSlot(str)
    def append_log_message(self, text: str):
        self.console_output.moveCursor(QTextCursor.MoveOperation.End)
        self.console_output.insertPlainText(text)
        if self.chk_autoscroll.isChecked():
            self.console_output.moveCursor(QTextCursor.MoveOperation.End)

    def update_gpu_telemetry(self):
        if torch.cuda.is_available():
            try:
                alloc = torch.cuda.memory_allocated(0) / (1024 ** 3)
                tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                self.lbl_gpu_stats.setText(f"GPU VRAM: {alloc:.2f} / {tot:.1f} GB")
            except Exception:
                self.lbl_gpu_stats.setText("GPU: CUDA Active")
        else:
            self.lbl_gpu_stats.setText("Device: CPU")

    def closeEvent(self, event):
        if self.is_running and self.suite_worker and self.suite_worker.isRunning():
            ans = QMessageBox.question(
                self,
                "Benchmark Running",
                "A benchmark training suite is currently running. Stop it and close?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.suite_worker.request_abort_all()
            self.suite_worker.wait(5000)
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = UR5eExperimentSuiteStudio()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
