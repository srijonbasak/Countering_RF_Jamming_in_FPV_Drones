#!/usr/bin/env python3
"""
YOLO26n (nano) Training Script for current 9-class dataset.

Parallels the `yolov8s.py` and YOLO11n scripts but loads the
lighter `yolo26n.pt` model for rapid experimentation before
scaling to larger backbones.

Features:
 - Dynamic class/name loading from local data.yaml
 - Path auto-correction (train/val/test)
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
	print("SYSTEM CONFIGURATION CHECK (YOLO26n)")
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
	"""Verify expected YOLO directory structure relative to data.yaml location."""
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
			count = len([
				f for f in os.listdir(p)
				if f.lower().endswith(('.jpg', '.jpeg', '.png', '.txt'))
			])
			print(f"✅ {rel}: {count} files")
		else:
			print(f"❌ Missing: {rel}")
			ok = False
	return ok


def load_config(yaml_path: str):
	"""Load data.yaml and sanitize train/val/test paths."""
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
			cfg[k] = fix(str(cfg[k]))
			if os.path.exists(cfg[k]):
				print(f"✅ {k} path: {cfg[k]}")
			else:
				print(f"❌ {k} path not found after correction: {cfg[k]}")
				return None

	return cfg


def train_yolo26n(data_yaml_path: str, project_name: str = "military_vehicle_detection"):
	"""Train YOLO26n with tuned hyperparameters for rapid experimentation."""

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
	run_name = f"yolo26n_exp_{timestamp}"
	out_dir = f"runs/{project_name}"

	print(f"\n🚀 Starting YOLO26n training run: {run_name}")
	print(f"📁 Output: {out_dir}/{run_name}")

	try:
		print("\n📥 Loading YOLO26n model checkpoint ...")
		model = YOLO('yolo26n.pt')

		if torch.cuda.is_available():
			torch.cuda.empty_cache()
			gc.collect()

		train_args = {
			'data': data_yaml_path,

			# Core training
			'epochs': 120,
			'patience': 20,
			'batch': 16,
			'imgsz': 640,

			# Optimization
			'optimizer': 'AdamW',
			'lr0': 0.0007,
			'lrf': 0.01,
			'momentum': 0.937,
			'weight_decay': 0.0005,
			'warmup_epochs': 3,
			'warmup_momentum': 0.8,
			'warmup_bias_lr': 0.1,

			# Dataloader
			'workers': 2,
			'cache': True,

			# Device / precision
			'device': 0,
			'amp': True,

			# Augmentation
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
			'mosaic': 0.9,
			'mixup': 0.05,
			'copy_paste': 0.0,

			# Output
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

		print(f"\n🎯 Training with {cfg['nc']} classes")
		print("Classes:", cfg['names'])

		start = time.time()
		results = model.train(**train_args)
		elapsed = time.time() - start
		print(f"\n🎉 Training finished in {elapsed/3600:.2f} hours")

		print("\n📊 Validating best weights...")
		val_res = model.val()
		try:
			print(f"   mAP@0.5: {val_res.box.map50:.4f}")
			print(f"   mAP@0.5:0.95: {val_res.box.map:.4f}")
		except Exception:
			print("   (Validation metrics structure unexpected)")

		best_path = f"{out_dir}/{run_name}/weights/best.pt"
		if os.path.exists(best_path):
			print(f"\n💾 Best model: {best_path}")
			best = YOLO(best_path)

			print("🔄 Exporting ONNX ...")
			best.export(format='onnx')

			print("🔄 Exporting TorchScript ...")
			best.export(format='torchscript')
		else:
			print("❌ Best weights not found; export skipped.")

		return results, best_path

	except Exception as e:
		print(f"❌ Training crashed: {e}")
		import traceback
		traceback.print_exc()
		return None


def main():
	"""Entry point for YOLO26n training."""
	root = Path(__file__).parent.resolve()
	data_yaml = root / 'data.yaml'
	if not data_yaml.exists():
		print(f"❌ data.yaml not found: {data_yaml}")
		return

	with open(data_yaml, 'r', encoding='utf-8') as f:
		cfg = yaml.safe_load(f) or {}

	print(f"🛡️ YOLO26n Training ({cfg.get('nc', '?')}-class dataset)")
	print("=" * 60)
	print(f"📂 Using data.yaml: {data_yaml}")
	print(f"🔠 Classes: {cfg.get('names')}")

	res = train_yolo26n(str(data_yaml))
	if res:
		print("\n✅ YOLO26n training pipeline complete.")
	else:
		print("\n❌ YOLO26n training pipeline failed.")


if __name__ == '__main__':
	main()
