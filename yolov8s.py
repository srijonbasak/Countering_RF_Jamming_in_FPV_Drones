#!/usr/bin/env python3
"""
YOLOv8s Training Script (Adjusted for current 9-class dataset in this repo)

Updates:
- Dynamically reflects number of classes from data.yaml (nc=9 for current dataset)
- Corrects directory check from 'valid' -> 'val'
- Ensures training summary prints the actual epochs configured
- Path auto-correction retained for train/val/test entries
"""

import os
import torch
import gc
from ultralytics import YOLO
from pathlib import Path
import yaml
import time
from datetime import datetime

def check_system():
    """Check system configuration and CUDA availability"""
    print("="*60)
    print("SYSTEM CONFIGURATION CHECK")
    print("="*60)
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"✅ CUDA Available: {torch.version.cuda}")
        print(f"✅ GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"✅ Current GPU Memory: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    else:
        print("❌ CUDA not available! Training will use CPU (very slow)")
        return False
    
    # Check PyTorch version
    print(f"✅ PyTorch Version: {torch.__version__}")
    
    # Check CPU cores
    print(f"✅ CPU cores available: {os.cpu_count()}")
    
    return True

def verify_dataset_structure(base_path):
    """Verify the dataset structure and paths (expects train/val/test)."""
    print(f"\n🔍 Verifying dataset structure at: {base_path}")
    
    # Check if base directory exists
    if not os.path.exists(base_path):
        print(f"❌ Base dataset path not found: {base_path}")
        return False
    
    # Check required directories
    # Expect YOLO standard: train, val, test (NOT 'valid')
    required_dirs = [
        'train/images', 'train/labels',
        'val/images', 'val/labels',
        'test/images', 'test/labels'
    ]
    
    all_good = True
    for dir_path in required_dirs:
        full_path = os.path.join(base_path, dir_path)
        if os.path.exists(full_path):
            count = len([f for f in os.listdir(full_path) if f.endswith(('.jpg', '.jpeg', '.png', '.txt'))])
            print(f"✅ {dir_path}: {count} files")
        else:
            print(f"❌ Missing: {dir_path}")
            all_good = False
    
    return all_good

def load_config(yaml_path: str):
    """Load dataset configuration and fix any broken relative paths.

    If the YAML contains '../train/images' style paths that point outside the
    project incorrectly, we rewrite them to local 'train/images', etc.
    Returns the (possibly adjusted) config dict.
    """
    print(f"\n📋 Loading dataset configuration from: {yaml_path}")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"data.yaml not found at {yaml_path}")

    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Basic info
    nc = config.get('nc')
    names = config.get('names')
    print(f"✅ Number of classes: {nc}")
    print(f"✅ Class names: {names}")

    yaml_dir = Path(yaml_path).parent.resolve()

    def _fix_path(p: str):
        # If already absolute and exists, keep it
        if os.path.isabs(p) and os.path.exists(p):
            return p
        # Try relative to yaml directory (normal YOLO behavior)
        rel_candidate = (yaml_dir / p).resolve()
        if rel_candidate.exists():
            return str(rel_candidate)
        # If path starts with ../ and pointing outside, try stripping leading ../
        cleaned = p.lstrip('./')
        alt = (yaml_dir / cleaned).resolve()
        if alt.exists():
            print(f"🔧 Corrected path '{p}' -> '{alt}'")
            return str(alt)
        # As last resort return original (will fail later if invalid)
        return p

    for split_key in ['train', 'val', 'test']:
        if split_key in config:
            original = str(config[split_key])
            fixed = _fix_path(original)
            config[split_key] = fixed
            if os.path.exists(fixed):
                print(f"✅ {split_key.capitalize()} path: {fixed}")
            else:
                print(f"❌ {split_key.capitalize()} path not found after correction attempt: {fixed}")
                return None

    return config

def train_yolov8s_improved(data_yaml_path, project_name="military_vehicle_detection"):
    """Train YOLOv8s using the provided data.yaml with tuned hyperparameters."""
    
    # Check system
    if not check_system():
        return None
    
    # Load dataset config FIRST (so paths are absolute for later checks)
    config = load_config(data_yaml_path)
    if not config:
        print("❌ Could not load dataset configuration.")
        return None

    # Verify dataset structure (now that paths are resolved)
    base_path = Path(data_yaml_path).parent.resolve()
    if not verify_dataset_structure(str(base_path)):
        print("⚠️ Proceeding despite structure warnings (paths were auto-corrected).")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"yolov8s_improved_{timestamp}"
    output_dir = f"runs/{project_name}"
    
    print(f"\n🚀 Starting IMPROVED YOLOv8s training...")
    print(f"📁 Output directory: {output_dir}/{run_name}")
    
    try:
        # Load YOLOv8s model
        print("\n📥 Loading YOLOv8s model...")
        model = YOLO('yolov8s.pt')  # Will download if not present
        
        # Clear GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        # Training configuration (tuned moderately for this 9-class dataset)
        train_args = {
            # Data
            'data': data_yaml_path,
            
            # Model & Training
            'epochs': 100,               # Total training epochs
            'patience': 15,            # Early stopping patience  
            'batch': 8,               # Optimal for RTX 5070
            'imgsz': 640,              # Standard image size
            
            # Optimization - LOWER LEARNING RATE for balanced dataset
            'optimizer': 'AdamW',      # AdamW is good for balanced data
            'lr0': 0.0005,            # REDUCED from 0.001 to 0.0005
            'lrf': 0.01,              # REDUCED final learning rate factor
            'momentum': 0.937,        # Standard momentum
            'weight_decay': 0.0005,   # Weight decay
            'warmup_epochs': 5,       # Increased warmup
            'warmup_momentum': 0.8,   # Warmup momentum
            'warmup_bias_lr': 0.1,    # Warmup bias learning rate
            
            # Data loading
            'workers': 2,             # Optimal for 8-core CPU
            'cache': True,            # Cache images for faster training
            
            # Hardware optimization
            'device': 0,              # Use GPU 0
            'amp': True,              # Mixed precision
            
            # REDUCED Augmentation for better convergence
            'hsv_h': 0.01,           # REDUCED HSV hue augmentation
            'hsv_s': 0.5,            # REDUCED HSV saturation augmentation  
            'hsv_v': 0.3,            # REDUCED HSV value augmentation
            'degrees': 5.0,          # REDUCED rotation degrees
            'translate': 0.05,       # REDUCED translation fraction
            'scale': 0.1,            # REDUCED scale fraction
            'shear': 1.0,            # REDUCED shear degrees
            'perspective': 0.0,      # DISABLED perspective augmentation
            'flipud': 0.0,           # No vertical flip for vehicles
            'fliplr': 0.3,           # REDUCED horizontal flip probability
            'mosaic': 0.8,           # REDUCED mosaic probability
            'mixup': 0.05,           # REDUCED mixup probability
            'copy_paste': 0.0,       # DISABLED copy-paste
            
            # Output
            'project': output_dir,
            'name': run_name,
            'save': True,            # Save model checkpoints
            'save_period': 10,       # Save every 10 epochs
            'plots': True,           # Generate training plots
            'verbose': True,         # Verbose output
            
            # Additional convergence settings
            'cos_lr': False,         # Disable cosine learning rate
            'close_mosaic': 15,      # Close mosaic augmentation after epoch 15
        }
        print("\n📊 Training Configuration Summary:")
        print(f"   - Epochs: {train_args['epochs']}")
        print(f"   - LR (lr0): {train_args['lr0']}")
        print("   - Reduced augmentation profile")
        print(f"   - Warmup epochs: {train_args['warmup_epochs']}")
        print("   - Auto-corrected data paths (if needed)")
        print()

        for key, value in train_args.items():
            print(f"     {key}: {value}")
        
        # Start training
        print(f"\n🎯 Starting training with {config['nc']} classes...")
        print("Classes:", config['names'])
        
        start_time = time.time()
        
        # Train the model
        results = model.train(**train_args)
        
        training_time = time.time() - start_time
        
        print(f"\n🎉 Training completed!")
        print(f"⏱️  Total training time: {training_time/3600:.2f} hours")
        print(f"📁 Results saved to: {output_dir}/{run_name}")
        
        # Validate the model
        print(f"\n📊 Running final validation...")
        val_results = model.val()
        
        print(f"\n📈 Final Validation Results:")
        print(f"   mAP@0.5: {val_results.box.map50:.4f}")
        print(f"   mAP@0.5:0.95: {val_results.box.map:.4f}")
        
        # Export model
        print(f"\n💾 Exporting best model...")
        best_model_path = f"{output_dir}/{run_name}/weights/best.pt"
        
        if os.path.exists(best_model_path):
            print(f"✅ Best model available at: {best_model_path}")
            
            # Load best model for export
            best_model = YOLO(best_model_path)
            
            # Export to different formats
            print("🔄 Exporting to different formats...")
            try:
                best_model.export(format='onnx')
                print("✅ ONNX export completed")
            except Exception as e:
                print(f"❌ ONNX export failed: {e}")
            
            try:
                best_model.export(format='torchscript')
                print("✅ TorchScript export completed")
            except Exception as e:
                print(f"❌ TorchScript export failed: {e}")
        
        return results, best_model_path
        
    except Exception as e:
        print(f"❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Entry point for training using local data.yaml (auto-detect class count)."""
    repo_root = Path(__file__).parent.resolve()
    data_yaml = repo_root / 'data.yaml'
    if not data_yaml.exists():
        print(f"❌ data.yaml not found at {data_yaml}")
        return

    # Peek nc and names for header (robust to missing keys)
    try:
        with open(data_yaml, 'r', encoding='utf-8') as f:
            tmp_cfg = yaml.safe_load(f) or {}
        nc_hdr = tmp_cfg.get('nc', '?')
        names_hdr = tmp_cfg.get('names')
        if isinstance(names_hdr, list):
            names_preview = ', '.join(map(str, names_hdr))
        else:
            names_preview = 'N/A'
    except Exception:
        nc_hdr = '?'
        names_preview = 'N/A'

    print(f"🛡️ YOLOv8s Training ({nc_hdr}-class dataset)")
    print("="*60)
    print(f"📂 Using data.yaml: {data_yaml}")
    print(f"🔠 Classes: {names_preview}")

    results = train_yolov8s_improved(str(data_yaml))
    if results:
        print("\n✅ Training pipeline finished.")
    else:
        print("\n❌ Training pipeline failed.")

if __name__ == "__main__":
    main()