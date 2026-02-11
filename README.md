## Project Overview

This repository brings together two closely related lines of work:

- **Real‑time military‑vehicle tracking and collision‑aware guidance** using YOLO‑based object detectors and monocular depth (MiDaS).
- **RF UAV jamming detection and classification**, including both feature‑based and spectrogram‑based machine‑learning pipelines.

The repository is organised as a set of self‑contained research scripts. Each script can be run independently, but they are designed to work with a common YOLO dataset (9 military‑vehicle classes) and with the RF jamming datasets inside `uavs_jamming_detection`.

---

## Contents and Key Scripts

- **`autolabel_video_tracks.py`**  
  Semi‑automatic labelling tool that uses GroundingDINO + ByteTrack to turn raw video frames into **YOLO‑format annotations**.  
  - Reads a folder of frames and produces `labels_all/*.txt` with `(class cx cy w h)` entries.  
  - Applies class mapping from rich language prompts (e.g. “battle tank”, “missile launcher truck”) to the final 9‑class YOLO taxonomy.  
  - Optionally saves a debug AVI preview with overlaid track IDs and labels to visually verify annotation quality.

- **`bench_latency_params.py`**  
  Lightweight **parameter and latency benchmark** for any Ultralytics YOLO model.  
  - Loads `--weights` and reports total parameter count, average inference latency (ms) and FPS at a configurable input size.  
  - Useful for comparing backbones (e.g. `yolov8s.pt` vs `yolo11n.pt` vs `yolo26n.pt`) on your target GPU.

- **`lite_modules.py`**  
  Collection of **lightweight backbone building blocks** used to construct “lite” variants of YOLO:
  - `ECALayer` and `SEBlock` for efficient channel‑wise attention.  
  - `DWConv` and `GhostConv` for depthwise‑separable and ghost convolutions.  
  - `LiteBottleneck` and `LiteC2f` as drop‑in, parameter‑efficient replacements for Ultralytics `C2f` blocks.

- **`midaspiplinetest.py`**  
  End‑to‑end **research pipeline** that fuses:
  - YOLO object detection and target selection (with optional class preference and target lock).  
  - MiDaS inverse‑depth estimation to reason about target range and obstacle proximity.  
  - A Kalman filter, PID controllers and robust “terminal proximity” logic to derive yaw and forward‑velocity commands.  
  - Rich 2×2 visualization (RGB view, depth heatmap, obstacle corridor and telemetry), optional video recording and CSV logging for offline analysis.

- **`run_4features.py`**  
  Utility for analysing the **feature‑based RF jamming dataset**:
  - Loads `Feature-based Approach/data.csv` from `uavs_jamming_detection`.  
  - Normalises the `Type` column to a binary label (clean vs jammed) and computes an **absolute Pearson correlation matrix** between the binary label and all numeric features.  
  - Saves the matrix as `correlation_matrix_absolute.csv` and a corresponding heatmap figure `absolute_correlation_heatmap.png`.

- **`train_yolov8n_lite.py`**  
  Training script for a **custom “YOLO26n Lite” detector** built by replacing Ultralytics `C2f` blocks with `LiteC2f` from `lite_modules.py`.  
  - Verifies dataset structure (`train/val/test` with `images/labels`).  
  - Trains with tuned hyper‑parameters (AdamW, moderate augmentation, early stopping) and writes results to `runs/military_vehicle_detection_lite/…`.  
  - Automatically exports the best checkpoint to **ONNX** and **TorchScript** for deployment.

- **`yolo11n.py`**  
  Training pipeline for the official **YOLO11n** nano model on the current 9‑class dataset.  
  - Performs thorough system and dataset checks, auto‑corrects relative paths in `data.yaml`, and prints class names from the YAML.  
  - Uses a training profile optimised for fast iteration (higher batch size, moderate augmentation, early stopping).  
  - After training, runs validation, reports mAP metrics and exports the best weights to ONNX and TorchScript.

- **`yolov8s.py`**  
  Improved **YOLOv8s** training script tuned for the same dataset.  
  - Automatically fixes `train/val/test` paths in `data.yaml` and validates directory structure.  
  - Uses a slightly **reduced augmentation and learning‑rate schedule** for stable convergence on the 9‑class military‑vehicle data.  
  - Trains, validates (reporting mAP@0.5 and mAP@0.5:0.95) and exports the best model to ONNX and TorchScript.

- **`yolov26n.py`**  
  Parallel to `yolo11n.py`, this script trains the **YOLO26n** nano backbone.  
  - Shares the same dataset and path‑correction logic and similar hyper‑parameter choices (AdamW, moderate augmentation).  
  - Designed for rapid experimentation with a slightly larger nano model, with automatic export of the best checkpoint.

- **`uavs_jamming_detection/`**  
  Upstream **UAVs Jamming Detection and Classification** package (kept largely as‑is).  
  - `Feature-based Approach/`: RF feature dataset(s), pre‑processed variants and traditional ML classifiers.  
  - `Spectrogram-based Approach/`: spectrogram datasets and CNN models (AlexNet, ResNet‑50, EfficientNet‑B0, VGG‑16) for 2‑class and 5‑class problems.  
  - See its own `README.md` for original authorship, usage notes and contact information.

---

## Getting Started

1. **Install dependencies**
   - Python 3.10+ recommended.  
   - Install core libraries:
     ```bash
     pip install ultralytics torch torchvision opencv-python supervision matplotlib pandas numpy pyyaml
     ```

2. **Prepare the YOLO dataset**
   - Place or reference your dataset via `data.yaml` in the repository root.  
   - Ensure the standard YOLO layout:
     - `train/images`, `train/labels`  
     - `val/images`, `val/labels`  
     - `test/images`, `test/labels`

3. **Typical workflows**
   - **Auto‑label video frames** into YOLO format:
     ```bash
     python autolabel_video_tracks.py --frames path/to/frames --out path/to/output --dino-weights path/to/groundingdino_weights.pth
     ```
   - **Train a detector** (examples):
     ```bash
     python yolov8s.py
     python yolo11n.py
     python yolov26n.py
     python train_yolov8n_lite.py
     ```
   - **Benchmark a trained model**:
     ```bash
     python bench_latency_params.py --weights runs/your_run/weights/best.pt --imgsz 640 --device cuda
     ```
   - **Run the MiDaS + YOLO hybrid research pipeline**:
     ```bash
     python midaspiplinetest.py
     ```
   - **Explore RF jamming features**:
     ```bash
     python run_4features.py
     ```

---

## Notes

- Many scripts assume a **CUDA‑enabled GPU**; they will technically run on CPU but much more slowly.  
- Paths (especially `data.yaml`, video sources and pretrained checkpoints) are intentionally kept explicit in the code so that you can adapt them to your local environment.  
- The code is structured for experimentation: feel free to duplicate and modify the training scripts to explore different architectures, augmentations and optimisation settings.

