#!/usr/bin/env python3
"""
YOLO11n (nano) Training Script for current 9-class dataset.

Parallels the `yolov8s.py` script but loads the lighter `yolo11n.pt` model
so you can experiment rapidly and iterate on hyperparameters before scaling
up to larger backbones.

Features:
 - Dynamic class/name loading from local data.yaml
 - Path auto-correction (train/val/test) like in yolov8s script
 - System + dataset structure checks
 - Slightly larger batch size (nano model uses less VRAM)
 - Moderately increased epochs with early stopping
 - Reduced/controlled augmentation profile for stability
 - Automatic ONNX + TorchScript export of the best weights

Adjust as needed for your hardware (e.g., increase batch if GPU memory allows).
"""

import os
import gc
import time
from pathlib import Path
from datetime import datetime
import yaml
import torch
from ultralytics import YOLO


def check_system():
	"""Check system configuration and CUDA availability."""
	print("=" * 60)
	print("SYSTEM CONFIGURATION CHECK (YOLO11n)")
	print("=" * 60)

	if torch.cuda.is_available():
		print(f"✅ CUDA Available: {torch.version.cuda}")
		print(f"✅ GPU Device: {torch.cuda.get_device_name(0)}")
		print(f"✅ GPU Memory Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
		print(f"✅ GPU Memory Allocated Now: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
	else:
		print("❌ CUDA not available. Training will fall back to CPU (very slow).")
		return False

	print(f"✅ PyTorch Version: {torch.__version__}")
	print(f"✅ CPU Cores: {os.cpu_count()}")
	return True


def verify_dataset_structure(base_path: str):
	"""Verify expected YOLO directory structure relative to data.yaml location.

	We expect: train/, val/, test/ each containing images/ and labels/.
	"""
	print(f"\n🔍 Checking dataset structure under: {base_path}")
	if not os.path.exists(base_path):
		print(f"❌ Base path not found: {base_path}")
		return False

	expected = [
		'train/images', 'train/labels',
		'val/images', 'val/labels',
		'test/images', 'test/labels'
	]

	ok = True
	for rel in expected:
		p = os.path.join(base_path, rel)
		if os.path.exists(p):
			count = len([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.txt'))])
			print(f"✅ {rel}: {count} files")
		else:
			print(f"❌ Missing: {rel}")
			ok = False
	return ok


def load_config(yaml_path: str):
	"""Load data.yaml and sanitize the train/val/test paths.

	If relative paths are malformed or use '../', we attempt to correct them
	relative to the directory of the yaml file.
	"""
	print(f"\n📋 Loading dataset config: {yaml_path}")
	if not os.path.exists(yaml_path):
		raise FileNotFoundError(f"data.yaml not found: {yaml_path}")

	with open(yaml_path, 'r', encoding='utf-8') as f:
		cfg = yaml.safe_load(f) or {}

	nc = cfg.get('nc')
	names = cfg.get('names')
	print(f"✅ nc: {nc}")
	print(f"✅ names: {names}")

	yaml_dir = Path(yaml_path).parent.resolve()

	def fix(p: str):
		if not isinstance(p, str):
			return p
		if os.path.isabs(p) and os.path.exists(p):
			return p
		candidate = (yaml_dir / p).resolve()
		if candidate.exists():
			return str(candidate)
		cleaned = p.lstrip('./')
		alt = (yaml_dir / cleaned).resolve()
		if alt.exists():
			print(f"🔧 Corrected '{p}' -> '{alt}'")
			return str(alt)
		return p

	for k in ['train', 'val', 'test']:
		if k in cfg:
			original = cfg[k]
			cfg[k] = fix(str(original))
			if os.path.exists(cfg[k]):
				print(f"✅ {k} path: {cfg[k]}")
			else:
				print(f"❌ {k} path not found after correction: {cfg[k]}")
				return None

	return cfg


def train_yolo11n(data_yaml_path: str, project_name: str = "military_vehicle_detection"):
	"""Train YOLO11n with tuned hyperparameters for rapid experimentation."""

	if not check_system():
		return None

	cfg = load_config(data_yaml_path)
	if not cfg:
		print("❌ Failed to load dataset configuration.")
		return None

	base_path = Path(data_yaml_path).parent.resolve()
	if not verify_dataset_structure(str(base_path)):
		print("⚠️ Dataset structure warnings detected. Continuing anyway.")

	timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
	run_name = f"yolo11n_exp_{timestamp}"
	out_dir = f"runs/{project_name}"

	print(f"\n🚀 Starting YOLO11n training run: {run_name}")
	print(f"📁 Output: {out_dir}/{run_name}")

	try:
		print("\n📥 Loading YOLO11n model checkpoint ...")
		model = YOLO('yolo11n.pt')  # Provided in repo or downloaded automatically

		if torch.cuda.is_available():
			torch.cuda.empty_cache()
			gc.collect()

		# Hyperparameters tuned for nano model (can handle higher batch)
		train_args = {
			'data': data_yaml_path,

			# Core training
			'epochs': 120,          # Slightly more epochs; nano converges fast
			'patience': 20,         # Early stopping patience
			'batch': 16,            # Increase if VRAM allows (try 32 next)
			'imgsz': 640,

			# Optimization
			'optimizer': 'AdamW',
			'lr0': 0.0007,          # Slightly higher to speed nano convergence
			'lrf': 0.01,
			'momentum': 0.937,
			'weight_decay': 0.0005,
			'warmup_epochs': 3,     # Nano warms up quickly
			'warmup_momentum': 0.8,
			'warmup_bias_lr': 0.1,

			# Dataloader
			'workers': 2,
			'cache': True,

			# Device / precision
			'device': 0,
			'amp': True,

			# Augmentation (kept conservative)
			'hsv_h': 0.015,
			'hsv_s': 0.5,
			'hsv_v': 0.3,
			'degrees': 5.0,
			'translate': 0.05,
			'scale': 0.15,
			'shear': 1.0,
			'perspective': 0.0,
			'flipud': 0.0,
			'fliplr': 0.35,
			'mosaic': 0.9,          # Slightly higher for nano to enrich diversity
			'mixup': 0.05,
			'copy_paste': 0.0,

			# Output / logging
			'project': out_dir,
			'name': run_name,
			'save': True,
			'save_period': 10,
			'plots': True,
			'verbose': True,

			# Advanced
			'cos_lr': False,
			'close_mosaic': 20,
		}

		print("\n📊 Training Configuration Summary (YOLO11n):")
		print(f"   - Epochs: {train_args['epochs']}")
		print(f"   - Batch: {train_args['batch']}")
		print(f"   - Base LR: {train_args['lr0']}")
		print(f"   - Warmup epochs: {train_args['warmup_epochs']}")
		print("   - Augmentations: mosaic, mixup (light), hsv, flips")
		print("   - Auto path correction: enabled")
		print()
		for k, v in train_args.items():
			print(f"     {k}: {v}")

		print(f"\n🎯 Training with {cfg['nc']} classes")
		print("Classes:", cfg['names'])

		start = time.time()
		results = model.train(**train_args)
		elapsed = time.time() - start
		print(f"\n🎉 Training finished in {elapsed/3600:.2f} hours")
		print(f"📁 Run artifacts: {out_dir}/{run_name}")

		print("\n📊 Validating best weights...")
		val_res = model.val()
		try:
			print(f"   mAP@0.5: {val_res.box.map50:.4f}")
			print(f"   mAP@0.5:0.95: {val_res.box.map:.4f}")
		except Exception:
			print("   (Validation metrics object structure unexpected)")

		best_path = f"{out_dir}/{run_name}/weights/best.pt"
		if os.path.exists(best_path):
			print(f"\n💾 Best model: {best_path}")
			best = YOLO(best_path)
			print("🔄 Exporting ONNX ...")
			try:
				best.export(format='onnx')
				print("✅ ONNX export done")
			except Exception as e:
				print(f"❌ ONNX export failed: {e}")
			print("🔄 Exporting TorchScript ...")
			try:
				best.export(format='torchscript')
				print("✅ TorchScript export done")
			except Exception as e:
				print(f"❌ TorchScript export failed: {e}")
		else:
			print("❌ Best weights file not found; export skipped.")

		return results, best_path

	except Exception as e:
		print(f"❌ Training crashed: {e}")
		import traceback
		traceback.print_exc()
		return None


def main():
	"""Entry point: discovers local data.yaml and launches YOLO11n training."""
	root = Path(__file__).parent.resolve()
	data_yaml = root / 'data.yaml'
	if not data_yaml.exists():
		print(f"❌ data.yaml not found: {data_yaml}")
		return

	# Pre-read for nice header
	try:
		with open(data_yaml, 'r', encoding='utf-8') as f:
			preview_cfg = yaml.safe_load(f) or {}
		nc_hdr = preview_cfg.get('nc', '?')
		names_hdr = preview_cfg.get('names')
		if isinstance(names_hdr, list):
			names_preview = ', '.join(map(str, names_hdr))
		else:
			names_preview = 'N/A'
	except Exception:
		nc_hdr = '?'
		names_preview = 'N/A'

	print(f"🛡️ YOLO11n Training ({nc_hdr}-class dataset)")
	print("=" * 60)
	print(f"📂 Using data.yaml: {data_yaml}")
	print(f"🔠 Classes: {names_preview}")

	res = train_yolo11n(str(data_yaml))
	if res:
		print("\n✅ YOLO11n training pipeline complete.")
	else:
		print("\n❌ YOLO11n training pipeline failed.")


if __name__ == '__main__':
	main()

