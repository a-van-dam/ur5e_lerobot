# UR5e LeRobot — Imitation Learning & Benchmarking Toolkit

An end-to-end robotics imitation learning toolkit for a **Universal Robots UR5e** arm equipped with an **OnRobot 2FG** parallel gripper and **1 or 2 USB cameras**, built on [Hugging Face LeRobot](https://github.com/huggingface/lerobot).

The project provides a complete suite of **PyQt6 desktop GUIs** covering the full workflow — from recording baseline reference paths and multimodal demonstration datasets, to training single policies or controlled multi-dataset benchmark studies, to deploying trained policies in smooth 30 Hz closed-loop control on the physical robot.

---

## What This Project Does

- **Hardware Control & Telemetry:** Streams 125 Hz UR5e joint states over RTDE (port `30004`), commands smooth motions and Freedrive over URScript sockets (port `30002`), and controls the OnRobot 2FG gripper over Modbus TCP.
- **Flexible Teleoperation & Hybrid Recording:** Record demonstrations using physical **Freedrive hand-guiding**, an **Xbox gamepad**, or **Hybrid Reference-Path Assist** (replaying a baseline trajectory with seamless human gamepad takeover for variable parts of a task).
- **Vision Pipeline:** Synchronized 30 FPS dual-camera capture (workspace + wrist camera) with automatic V4L2 device discovery, MJPG streaming, interactive Region-of-Interest (ROI) masking, and software auto/manual focus control for supported webcams.
- **Policy Training & Research Benchmarking:** Train **ACT** (Action Chunking with Transformers), **Diffusion Policy**, or **VQ-BeT** locally on GPU, and run reproducible multi-dataset / data-scaling studies with automatic CSV and PNG/SVG figure exports.
- **Safe Closed-Loop Deployment:** Evaluate any trained checkpoint on the UR5e with temporal ensembling, EMA filtering, joint jump/velocity/acceleration safety guards, and a `--mock` simulation mode for offline testing without hardware.

---

## Included GUIs (Step-by-Step Workflow)

Run all GUIs from the repository root directory:

### 1. Reference Path Studio (`gui/gui_reference_path.py`)
```bash
python gui/gui_reference_path.py
```
Records and manages reusable baseline trajectories saved in `reference_paths/*.csv` (ignored by Git since they are specific to your table and setup).
- Record trajectories via Freedrive or Xbox gamepad, preview/replay them deterministically, and save or update your table's default start pose (`config/default_start_position.json`).
- Includes live dual-camera views with software focus controls and manual 6-DoF joint jogging.

### 2. Dataset Recorder Studio (`gui/gui_recorder.py`)
```bash
python gui/gui_recorder.py
# Run offline without physical hardware:
python gui/gui_recorder.py --mock
```
Collects synchronized 30 FPS multimodal demonstrations (6 UR5e joints + gripper width + 1 or 2 RGB/grayscale cameras) directly into **LeRobot v3.0** format under `datasets/`.
- **Three recording modes:** Freedrive hand-guiding, Xbox gamepad teleoperation, or **Hybrid Reference-Path Assist** (replays a reference path and lets you take over with the gamepad at any time — recording continues manually after the path ends until you end the episode).
- **Camera tools:** Interactive ROI crop masking (saved with the dataset and reused automatically during testing), camera switching/swapping, and per-camera auto/manual focus sliders.
- **Safe dataset management:** Background subprocess H.264/Parquet encoding (`training/save_episode_worker.py`), clean episode deletion with automatic re-indexing, and a built-in hardware test runner.
- **Hotkeys:** `Space` Start/End episode · `C` Cancel & discard episode · `Esc` Stop session.

### 3. Policy Training Studio (`gui/gui_trainer.py`)
```bash
python gui/gui_trainer.py
```
Trains a single imitation learning model (**ACT**, **Diffusion Policy**, or **VQ-BeT**) on a recorded dataset using your local GPU.
- Configure all training settings across 3 tabs: dataset & RGB/grayscale mode, optimization steps, batch size, differential policy/vision-backbone learning rates, proprioception state noise, GPU visual augmentations, chunk horizon, temporal ensembling, validation split, and checkpoint frequency.
- Uses a **stratified episode-level train/validation split** with full frame shuffling across episodes, automatic dataset integrity verification before training starts, live loss curves, GPU VRAM monitoring, and one-click offline vision-sensitivity checks.

### 4. Multi-Dataset Experiment & Benchmark Suite (`gui/gui_experiment_suite.py`)
```bash
python gui/gui_experiment_suite.py
```
Automates controlled multi-model training studies for comparing datasets and measuring data efficiency (e.g., demonstrations recorded *with* vs. *without* a reference path).
- **Fully configurable experiment matrix:** Select one or two datasets, choose any combination of **dataset fractions** (preset checkboxes such as `100%`, `75%`, `50%`, `25%`, `10%`, plus a custom field for any other percentages), set one or multiple **random seeds**, and configure a single set of global hyperparameters shared across all runs.
- **Controlled splitting:** Holds out a fixed validation split per dataset across all fractions and builds nested random (or chronological) training subsets without duplicating dataset files on disk, with optional subset-only normalization stats to prevent leakage.
- **Queue control & exports:** Shows estimated runtime and disk usage, supports pausing after the current run, skipping runs, and resuming interrupted studies (`study_state.json`), saves periodic/milestone checkpoints for comparing shorter vs. longer training, and exports paper-ready `summary_table.csv`, `all_curves.csv`, `checkpoint_index.csv`, and PNG/SVG comparison plots into `outputs/experiments/<study_name>/exports/`.

### 5. Policy Testing & Rollout Studio (`gui/gui_tester.py`)
```bash
python gui/gui_tester.py
# Run offline without physical hardware:
python gui/gui_tester.py --mock
```
Evaluates trained policies live on the UR5e in closed-loop 30 Hz control.
- **Folder-scoped checkpoint browser:** Browse to any folder (e.g., `outputs/train/` or a specific study/run inside `outputs/experiments/`) to list only the checkpoints inside that folder and its subfolders, then click **Reload Model** to load the chosen checkpoint (with a clear readout of the currently loaded model).
- Automatically matches the loaded checkpoint's camera count, native image resolution, RGB/grayscale mode, ROI masks, and temporal ensembling settings.
- Provides trajectory plan preview before motion, configurable EMA smoothing and joint jump/velocity/acceleration safety limits, manual joint/gamepad jogging, Start/Home presets, and explicit user-only Freedrive toggling.

---

## Repository Structure

```text
ur5e_lerobot/
├── gui/                                   # PyQt6 desktop applications
│   ├── gui_reference_path.py              # Reference trajectory recorder & editor
│   ├── gui_recorder.py                    # Teleoperation & dataset recording studio
│   ├── gui_trainer.py                     # Single-model policy training studio
│   ├── gui_experiment_suite.py            # Multi-dataset scaling & benchmark studio
│   └── gui_tester.py                      # Autonomous policy evaluation studio
│
├── training/                              # Training engine, integrity & benchmark tools
│   ├── train_robot.py                     # Core LeRobot ACT / Diffusion / VQ-BeT trainer
│   ├── dataset_utils.py                   # Dataset integrity check, safe deletion & repair
│   ├── experiment_utils.py                # Subset splitting, resume state & CSV/SVG exports
│   ├── save_episode_worker.py             # Isolated H.264/Parquet episode encoder
│   └── check_vision_sensitivity.py        # Offline visual-attention diagnostic
│
├── hardware/                              # Robot, gripper, camera & teleop drivers
│   ├── ur5e/                              # LeRobot UR5e wrapper (UR5eRobot & config)
│   ├── onrobot_gripper.py                 # OnRobot 2FG Modbus TCP gripper controller
│   ├── gamepad_controller.py              # Xbox gamepad teleoperation controller
│   ├── path_manager.py                    # Reference trajectory I/O, replay & smoothing
│   ├── hybrid_path_runner.py              # Hybrid reference-path + manual takeover runner
│   ├── camera_utils.py                    # V4L2 camera discovery, MJPG capture & focus API
│   ├── camera_roi.py                      # Camera ROI masking & metadata helpers
│   ├── camera_focus_widget.py             # Reusable PyQt6 auto/manual focus control widget
│   └── start_position_config.py           # Shared start-pose loader/saver
│
├── scripts/                               # CLI utilities & hardware verification tests
│   ├── test_lerobot_ur5e.py               # 5-phase UR5e + gripper verification suite
│   ├── test_webcam.py                     # Live USB camera & manual focus preview
│   ├── test_freedrive.py                  # 10-second physical hand-guiding test
│   ├── record_freedrive_dataset.py        # CLI freedrive dataset recorder
│   └── test_policy.py                     # CLI policy evaluation script
│
├── config/                                # Local setup configs (live files gitignored)
│   └── default_start_position.example.json
│
├── datasets/                              # (gitignored) Recorded LeRobot v3.0 datasets
├── outputs/                               # (gitignored) Trained models & benchmark studies
├── reference_paths/                       # (gitignored) Table-specific reference paths (*.csv)
├── environment.yml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Prerequisites

1. **Create and activate the Conda environment:**
   ```bash
   conda env create -f environment.yml
   conda activate ur5e_lerobot
   ```

2. **Network & Hardware Setup:**
   - Default UR5e IP: `192.168.1.102` (URScript port `30002`, RTDE port `30004`). Ensure the host PC has a static IP on the same subnet (e.g., `192.168.1.100`).
   - Connect your USB workspace / wrist cameras (discovered automatically via V4L2).
   - Optional: copy `config/default_start_position.example.json` to `config/default_start_position.json` (or click **Set Start** in any GUI) to save your table's start pose.

3. **Verify Hardware (CLI):**
   ```bash
   python scripts/test_lerobot_ur5e.py        # Test UR5e RTDE, motion & OnRobot gripper
   python scripts/test_webcam.py              # Preview connected cameras & focus control
   python scripts/test_freedrive.py           # Quick 10s Freedrive hand-guiding test
   python training/dataset_utils.py datasets/<dataset_name>   # Check dataset integrity
   ```

---

## Credits

This codebase was produced with **Gemini 4 Neon**.
