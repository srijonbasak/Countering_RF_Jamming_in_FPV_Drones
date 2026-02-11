#!/usr/bin/env python3
import time
import torch
from ultralytics import YOLO


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def measure_latency_torch(model: torch.nn.Module, imgsz=640, device="cuda", iters=200, warmup=50):
    model.eval().to(device)
    x = torch.randn(1, 3, imgsz, imgsz, device=device)

    # warmup
    for _ in range(warmup):
        _ = model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(iters):
        _ = model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.time()

    ms = (t1 - t0) * 1000.0 / iters
    return ms


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="path to best.pt or any .pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    y = YOLO(args.weights)
    m = y.model

    params = count_params(m)
    latency_ms = measure_latency_torch(m, imgsz=args.imgsz, device=args.device)

    print(f"weights: {args.weights}")
    print(f"imgsz: {args.imgsz}")
    print(f"params: {params:,}")
    print(f"latency_ms: {latency_ms:.3f}")
    print(f"fps: {1000.0/latency_ms:.2f}")


if __name__ == "__main__":
    main()
