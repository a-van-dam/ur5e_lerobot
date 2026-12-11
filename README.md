# UR5e Integration for Hugging Face LeRobot

Hardware wrapper, PyQt6 teleoperation & training studios, and multi-dataset benchmarking suite for controlling a **Universal Robots UR5e** arm with an **OnRobot 2FG** gripper, recording synchronized dual-camera LeRobot v3.0 datasets, and training/evaluating imitation learning policies (ACT, Diffusion Policy, VQ-BeT) with [Hugging Face LeRobot](https://github.com/huggingface/lerobot).

---

## Architecture Overview

```text
       ┌──────────────────────── LeRobot Framework ────────────────────────┐
       │                                                                   │
       │   GUI Studios / Training Engine / Experiment Suite / Rollout      │
       │                                │                                  │
       │                     make_robot_from_config()                      │
       │                                │                                  │
       │                     ┌──────────▼──────────┐                       │
       │                     │      UR5eRobot      │                       │
       │                     └────┬───────────┬────┘                       │
       └──────────────────────────┼───────────┼────────────────────────────┘
                                  │           │
                     125 Hz State │           │ Motion & Freedrive
                 (Port 30004 RTDE)│           │ (Port 30002 Socket)
                                  ▼           ▼
                      ┌───────────────────────────┐
                      │  Universal Robots UR5e    │
                      │  (PolyScope 192.168.1.x)  │
                      └───────────────────────────┘
```

* **Telemetry (Port 30004)**: 125 Hz joint state streaming (`q`, `qd`, TCP pose) via `rtde_receive.RTDEReceiveInterface`.
* **Motion & Freedrive (Port 30002)**: Direct URScript socket interface (`movej`, `speedj`, `freedrive_mode`).
* **Gripper (Modbus TCP)**: OnRobot 2FG gripper control (`hardware/onrobot_gripper.py`).
* **Dual USB Cameras**: V4L2/MJPG capture with dynamic camera discovery, ROI masking, and software focus control (`hardware/camera_utils.py`).

---

## Repository Structure

```text
ur5e_lerobot/
├── gui/                                   # PyQt6 Desktop Applications
│   ├── gui_recorder.py                    # Teleoperation, hybrid path & dataset recording studio
│   ├── gui_reference_path.py              # Reference trajectory recorder & editor
│   ├── gui_trainer.py                     # Single-model policy training studio
│   ├── gui_experiment_suite.py            # Multi-dataset scaling & paper benchmark studio
│   └── gui_tester.py                      # Autonomous closed-loop policy evaluation studio
│
├── training/                              # Training Engine, Integrity & Benchmark Tools
│   ├── train_robot.py                     # Core LeRobot ACT / Diffusion / VQ-BeT trainer
│   ├── dataset_utils.py                   # Dataset validation, safe episode deletion & repair
│   ├── experiment_utils.py                # Nested data splits, state persistence & CSV/SVG exports
│   ├── save_episode_worker.py             # Isolated subprocess H.264/Parquet episode encoder
│   └── check_vision_sensitivity.py        # Offline visual-attention diagnostic
│
├── hardware/                              # Hardware Drivers, Cameras, Teleop & Path Control
│   ├── ur5e/                              # LeRobot UR5e robot wrapper package
│   │   ├── __init__.py
│   │   ├── configuration_ur5e.py          # UR5eRobotConfig
│   │   └── robot_ur5e.py                  # UR5eRobot implementation
│   ├── onrobot_gripper.py                 # OnRobot 2FG Modbus TCP gripper controller
│   ├── gamepad_controller.py              # Xbox controller teleoperation engine
│   ├── path_manager.py                    # Reference path I/O, replay & smoothing
│   ├── hybrid_path_runner.py              # Hybrid reference-path + manual takeover runner
│   ├── camera_utils.py                    # V4L2 camera discovery, MJPG capture & focus API
│   ├── camera_roi.py                      # Camera ROI black-out masking & metadata helpers
│   ├── camera_focus_widget.py             # PyQt6 auto/manual focus control widget
│   └── start_position_config.py           # Shared start-pose loader/saver
│
├── scripts/                               # CLI Utilities & Hardware Verification
│   ├── test_lerobot_ur5e.py               # 5-phase UR5e + gripper diagnostic suite
│   ├── test_webcam.py                     # Live USB camera & focus preview
│   ├── test_freedrive.py                  # 10-second physical hand-guiding test
│   ├── record_freedrive_dataset.py        # CLI freedrive demonstration recorder
│   └── test_policy.py                     # CLI autonomous policy evaluation
│
├── config/                                # Local machine/table configs (gitignored)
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

## Prerequisites

1. **Conda Environment**:
   ```bash
   conda env create -f environment.yml
   conda activate ur5e_lerobot
   ```

2. **Robot Network Configuration**:
   * Default Robot IP: `192.168.1.102` (Port `30002` URScript, Port `30004` RTDE).
   * Copy `config/default_start_position.example.json` to `config/default_start_position.json` (or click **Set Start** in any GUI) to save your table's home/start pose.

---

## Quickstart

Run all applications from the repository root:

### 1. Record a Reference Path (Optional)
```bash
python gui/gui_reference_path.py
```

### 2. Record Demonstrations (Dataset Studio)
```bash
python gui/gui_recorder.py
# Without physical hardware:
python gui/gui_recorder.py --mock
```
* Hotkeys: **`Space`** Start/End episode, **`C`** Cancel/Discard episode, **`Esc`** Stop session.

### 3. Train a Single Policy
```bash
python gui/gui_trainer.py
```

### 4. Run a Multi-Dataset Scaling & Benchmark Study
```bash
python gui/gui_experiment_suite.py
```
* Trains multiple models across datasets and nested data fractions (`100% / 75% / 50% / 25%`) with a fixed held-out validation split and exports paper-ready CSV tables and PNG/SVG plots into `outputs/experiments/<study_name>/exports/`.

### 5. Evaluate Trained Policies on the Robot
```bash
python gui/gui_tester.py
# Simulation / mock mode:
python gui/gui_tester.py --mock
```

### 6. CLI Diagnostics & Utilities
```bash
python scripts/test_lerobot_ur5e.py        # 5-phase UR5e + gripper verification
python scripts/test_webcam.py              # Live USB camera & manual focus check
python scripts/test_freedrive.py           # 10s freedrive test
python training/dataset_utils.py datasets/<name>   # Validate dataset integrity
```
