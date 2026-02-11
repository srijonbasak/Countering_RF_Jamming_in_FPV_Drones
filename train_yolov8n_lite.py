#!/usr/bin/env python3
import os
import gc
import time
from pathlib import Path
from datetime import datetime

import yaml
import torch
from ultralytics import YOLO

# Our custom lightweight blocks
from lite_modules import LiteC2f

# Ultralytics original block to detect/replace
try:
    from ultralytics.nn.modules.block import C2f
except Exception:
    C2f = None


def replace_c2f_modules(yolo: YOLO, use_dw=True, attn="eca", verbose=True):
    """
    Replaces all instances of ultralytics.nn.modules.block.C2f with LiteC2f.
    Keeps same (c1, c2, n, shortcut, e) when possible.
    """
    if C2f is None:
        raise RuntimeError("Could not import Ultralytics C2f. Ultralytics API may have changed.")

    model = yolo.model
    replaced = 0

    for name, module in model.named_modules():
        # We need parent reference to actually replace, so iterate children
        pass

    def _replace_in_parent(parent):
        nonlocal replaced
        for child_name, child in parent.named_children():
            if isinstance(child, C2f):
                # Extract attributes if available (Ultralytics C2f has these in most versions)
                # Fallback safely if missing
                c2 = getattr(child, "c2", None)
                c1 = getattr(child, "c1", None)
                n = getattr(child, "n", None)
                shortcut = getattr(child, "shortcut", False)
                e = getattr(child, "e", 0.5)

                # If some attrs missing, infer from layers
                if c1 is None or c2 is None:
                    # Best-effort inference:
                    # cv1 is Conv(c1, 2*c_, 1,1), so input channels are cv1.conv.in_channels
                    # output channels are cv2.conv.out_channels (if present)
                    try:
                        c1 = child.cv1.conv.in_channels
                    except Exception:
                        c1 = None
                    try:
                        c2 = child.cv2.conv.out_channels
                    except Exception:
                        c2 = None
                if n is None:
                    try:
                        n = len(child.m)
                    except Exception:
                        n = 1
                if c1 is None or c2 is None:
                    raise RuntimeError("Could not infer C2f channels; cannot replace safely.")

                new_block = LiteC2f(
                    c1=c1,
                    c2=c2,
                    n=n,
                    shortcut=shortcut,
                    e=e,
                    use_dw=use_dw,
                    attn=attn
                )

                setattr(parent, child_name, new_block)
                replaced += 1
                if verbose:
                    print(f"✅ Replaced C2f -> LiteC2f at: {child_name} (c1={c1}, c2={c2}, n={n}, e={e}, attn={attn}, dw={use_dw})")
            else:
                _replace_in_parent(child)

    _replace_in_parent(model)

    if verbose:
        print(f"\n🔁 Total C2f replaced: {replaced}")
    return replaced


def verify_dataset_structure(base_path: str):
    expected = [
        'train/images', 'train/labels',
        'val/images', 'val/labels',
        'test/images', 'test/labels'
    ]
    ok = True
    for rel in expected:
        p = os.path.join(base_path, rel)
        if not os.path.exists(p):
            print(f"❌ Missing: {rel}")
            ok = False
        else:
            print(f"✅ Found: {rel}")
    return ok


def load_config(yaml_path: str):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def train_yolo26n_lite(data_yaml_path: str, project_name="military_vehicle_detection_lite"):
    # Load pretrained YOLO26n
    print("\n📥 Loading base model: yolo26n.pt")
    yolo = YOLO("yolov8n.pt")

    # Replace blocks
    print("\n🧩 Replacing heavy blocks (C2f) -> LiteC2f (Ghost + ECA + DWConv)...")
    replaced = replace_c2f_modules(yolo, use_dw=True, attn="eca", verbose=True)
    if replaced == 0:
        print("⚠️ No C2f blocks were replaced. Check if YOLO26n uses different blocks.")
    else:
        print("✅ Architecture modification applied.")

    # Dataset checks
    cfg = load_config(data_yaml_path)
    base_path = Path(data_yaml_path).parent.resolve()
    verify_dataset_structure(str(base_path))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"yolo26n_lite_{timestamp}"
    out_dir = f"runs/{project_name}"

    # Training args (you can tune)
    train_args = {
        "data": data_yaml_path,
        "epochs": 120,
        "patience": 20,
        "batch": 16,
        "imgsz": 640,

        "optimizer": "AdamW",
        "lr0": 0.0007,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "warmup_epochs": 3,

        "workers": 2,
        "cache": True,

        "device": 0 if torch.cuda.is_available() else "cpu",
        "amp": True,

        # Augmentation (keep stable)
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.3,
        "degrees": 5.0,
        "translate": 0.05,
        "scale": 0.15,
        "shear": 1.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.35,
        "mosaic": 0.9,
        "mixup": 0.05,
        "copy_paste": 0.0,
        "close_mosaic": 20,

        "project": out_dir,
        "name": run_name,
        "save": True,
        "save_period": 10,
        "plots": True,
        "verbose": True,
    }

    # Optional: early-stage stabilization for new blocks
    # You can freeze first few layers if needed (uncomment)
    # yolo.model.requires_grad_(True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\n🚀 Training run: {run_name}")
    print(f"📁 Output dir: {out_dir}/{run_name}")

    start = time.time()
    results = yolo.train(**train_args)
    elapsed = time.time() - start
    print(f"\n🎉 Done in {elapsed/3600:.2f} hours")

    best_path = f"{out_dir}/{run_name}/weights/best.pt"
    if os.path.exists(best_path):
        print(f"\n💾 Best weights: {best_path}")
        best = YOLO(best_path)
        print("🔄 Exporting ONNX...")
        best.export(format="onnx")
        print("🔄 Exporting TorchScript...")
        best.export(format="torchscript")
    else:
        print("❌ best.pt not found (export skipped).")

    return results, best_path


def main():
    root = Path(__file__).parent.resolve()
    data_yaml = root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    print("🛡️ YOLO26n Lite Training (Ghost + ECA)")
    print(f"📂 data.yaml: {data_yaml}")

    train_yolo26n_lite(str(data_yaml))


if __name__ == "__main__":
    main()
