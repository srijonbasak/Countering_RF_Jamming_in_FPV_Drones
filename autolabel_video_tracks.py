import cv2
import yaml
import shutil
import argparse
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict, Counter

import torch
from PIL import Image

import supervision as sv

import groundingdino.util.inference as inference_utils
from autodistill_grounding_dino import GroundingDINO
from autodistill.detection import CaptionOntology


# -----------------------------
# YOLO classes (final dataset order)
# -----------------------------
YOLO_CLASSES = [
    "tank", "icbm", "missile_vehicle", "air_defence", "artillery",
    "truck", "container", "watch_tower", "burned_vehicle", "soldier",
]
YOLO_ID = {c: i for i, c in enumerate(YOLO_CLASSES)}


# -----------------------------
# ✅ IMPORTANT: CaptionOntology MUST be {caption: class}
# Multiple captions can map to the same class (synonyms).
# -----------------------------
DINO_CAPTION_TO_CLASS = {
    # tank
    "tank": "tank",
    "battle tank": "tank",
    "armored tank": "tank",
    "tracked tank": "tank",

    # icbm / TEL
    "icbm": "icbm",
    "missile transporter erector launcher": "icbm",
    "TEL truck": "icbm",
    "ballistic missile launcher truck": "icbm",
    "missile launcher truck": "icbm",

    # missile vehicle
    "multiple rocket launcher truck": "missile_vehicle",
    "rocket launcher truck": "missile_vehicle",
    "rocket pod vehicle": "missile_vehicle",

    # air defence
    "air defense vehicle": "air_defence",
    "radar truck": "air_defence",
    "SAM launcher vehicle": "air_defence",
    "mobile air defence system": "air_defence",

    # artillery
    "howitzer": "artillery",
    "towed artillery gun": "artillery",
    "artillery cannon": "artillery",

    # truck
    "military cargo truck": "truck",
    "cargo truck": "truck",
    "truck": "truck",

    # container
    "shipping container": "container",
    "cargo container": "container",
    "container": "container",

    # watch tower
    "watch tower": "watch_tower",
    "observation tower": "watch_tower",
    "guard tower": "watch_tower",

    # burned vehicle
    "burned vehicle wreck": "burned_vehicle",
    "destroyed vehicle": "burned_vehicle",
    "wrecked vehicle": "burned_vehicle",

    # soldier
    "soldier": "soldier",
    "armed soldier": "soldier",
    "person": "soldier",
}


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    frames_dir: Path
    out_root: Path
    dino_weights: Path | None
    max_frames: int | None = None

    dino_box_threshold: float = 0.30
    det_min_conf: float = 0.25
    nms_iou: float = 0.50

    min_box_area_frac: float = 0.00010
    max_box_area_frac: float = 0.85

    # tracking stabilization
    lock_min_votes: int = 3
    lock_margin: float = 0.35

    save_debug_video: bool = True
    debug_fps: int = 30


# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def xyxy_to_yolo(xyxy, w, h):
    x1, y1, x2, y2 = xyxy
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return (cx / w, cy / h, bw / w, bh / h)

def patch_dino_loader(weights: Path):
    def forced_load_model(model_config_path, model_checkpoint_path, *args, **kwargs):
        if not weights.exists():
            raise FileNotFoundError(f"GroundingDINO weights not found: {weights}")
        args_config = inference_utils.SLConfig.fromfile(model_config_path)
        args_config.device = kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        model = inference_utils.build_model(args_config)
        checkpoint = torch.load(str(weights), map_location="cpu")
        model.load_state_dict(inference_utils.clean_state_dict(checkpoint["model"]), strict=False)
        model.eval()
        return model
    inference_utils.load_model = forced_load_model

def open_windows_debug_writer(debug_dir: Path, fps: int, w: int, h: int):
    """
    Windows-safe: AVI + MJPG.
    (MP4 often fails due to missing codecs in OpenCV builds.)
    """
    ensure_dir(debug_dir)
    out_path = debug_dir / "debug_preview.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if writer.isOpened():
        print(f"[INFO] Debug video: {out_path}")
        return writer, out_path
    writer.release()
    print("[WARN] VideoWriter failed. Debug video disabled.")
    return None, None


# -----------------------------
# Main
# -----------------------------
def run(cfg: Config):
    cfg.frames_dir = cfg.frames_dir.resolve()
    cfg.out_root = cfg.out_root.resolve()

    labels_all = cfg.out_root / "labels_all"
    debug_dir = cfg.out_root / "debug"
    ensure_dir(labels_all)
    ensure_dir(debug_dir)

    frame_paths = sorted([p for p in cfg.frames_dir.glob("*") if p.suffix.lower() in [".jpg", ".png", ".jpeg"]])
    if not frame_paths:
        raise RuntimeError(f"No frames found in: {cfg.frames_dir}")

    if cfg.max_frames is not None:
        frame_paths = frame_paths[:cfg.max_frames]
        print(f"[INFO] Using first {len(frame_paths)} frames (--max-frames)")

    # Patch weights loader
    if cfg.dino_weights is not None:
        patch_dino_loader(cfg.dino_weights)

    # ✅ correct ontology direction
    ontology = CaptionOntology(DINO_CAPTION_TO_CLASS)
    dino = GroundingDINO(ontology=ontology, box_threshold=cfg.dino_box_threshold)

    # IMPORTANT:
    # ontology.classes() returns a list aligned with the captions internally.
    # With multiple captions -> same class, this list contains duplicates like ["tank","tank","tank",...]
    dino_classes = dino.ontology.classes()
    print(f"[INFO] DINO class labels (index-aligned): {dino_classes[:15]} ... (total={len(dino_classes)})")

    tracker = sv.ByteTrack()

    # Track votes over final YOLO classes
    track_votes = defaultdict(lambda: np.zeros((len(YOLO_CLASSES),), dtype=np.float32))
    track_seen = Counter()
    track_locked = {}  # tid -> cls_id

    # Debug writer
    writer = None
    writer_path = None
    if cfg.save_debug_video:
        first = cv2.imread(str(frame_paths[0]))
        if first is not None:
            h0, w0 = first.shape[:2]
            writer, writer_path = open_windows_debug_writer(debug_dir, cfg.debug_fps, w0, h0)

    total_lines = 0
    frames_with_labels = 0
    unknown_label_count = 0
    no_trackid_count = 0

    print(f"[INFO] Processing {len(frame_paths)} frames...")

    for i, fp in enumerate(frame_paths):
        bgr = cv2.imread(str(fp))
        if bgr is None:
            (labels_all / f"{fp.stem}.txt").write_text("", encoding="utf-8")
            continue

        h, w = bgr.shape[:2]
        dbg = bgr.copy()

        det: sv.Detections = dino.predict(str(fp))
        if det is None or getattr(det, "confidence", None) is None or len(det) == 0:
            (labels_all / f"{fp.stem}.txt").write_text("", encoding="utf-8")
            if writer is not None:
                writer.write(dbg)
            continue

        # conf filter
        det = det[det.confidence >= cfg.det_min_conf]
        if len(det) == 0:
            (labels_all / f"{fp.stem}.txt").write_text("", encoding="utf-8")
            if writer is not None:
                writer.write(dbg)
            continue

        # nms reduce duplicates
        det = det.with_nms(threshold=cfg.nms_iou, class_agnostic=True)

        # track
        det = tracker.update_with_detections(det)

        # safety arrays
        class_ids = det.class_id if det.class_id is not None else np.full((len(det),), -1, dtype=int)
        track_ids = det.tracker_id if det.tracker_id is not None else np.full((len(det),), -1, dtype=int)

        lines = []

        for xyxy, conf, cid, tid in zip(det.xyxy, det.confidence, class_ids, track_ids):
            if tid is None or int(tid) < 0:
                no_trackid_count += 1
                continue
            tid = int(tid)
            track_seen[tid] += 1

            x1, y1, x2, y2 = map(int, xyxy.tolist())
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            area_frac = ((x2 - x1) * (y2 - y1)) / float(w * h)
            if area_frac < cfg.min_box_area_frac or area_frac > cfg.max_box_area_frac:
                continue

            if cid is None or int(cid) < 0 or int(cid) >= len(dino_classes):
                continue

            # ✅ map dino class_id -> class label (tank/icbm/...)
            label = str(dino_classes[int(cid)]).strip()

            if label not in YOLO_ID:
                unknown_label_count += 1
                continue

            cls_id = YOLO_ID[label]

            # vote/lock by track
            track_votes[tid][cls_id] += float(conf)

            if tid not in track_locked:
                v = track_votes[tid]
                top1 = int(v.argmax())
                top2 = float(np.sort(v)[-2]) if len(v) >= 2 else 0.0
                margin = float(v[top1] - top2)
                if track_seen[tid] >= cfg.lock_min_votes and margin >= cfg.lock_margin:
                    track_locked[tid] = top1

            final_cls = track_locked.get(tid, int(track_votes[tid].argmax()))

            xn, yn, wn, hn = xyxy_to_yolo((x1, y1, x2, y2), w, h)
            if wn <= 0 or hn <= 0:
                continue

            lines.append(f"{final_cls} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}")

            # draw debug overlay
            cv2.rectangle(dbg, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.putText(
                dbg, f"id:{tid} {YOLO_CLASSES[final_cls]} {float(conf):.2f}",
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )

        (labels_all / f"{fp.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        if lines:
            frames_with_labels += 1
            total_lines += len(lines)

        if writer is not None:
            writer.write(dbg)

        if i % 10 == 0:
            print(
                f"[INFO] Frame {i}/{len(frame_paths)} | "
                f"lines_total={total_lines} locked_tracks={len(track_locked)} "
                f"unknown_label_skips={unknown_label_count}",
                flush=True
            )

    if writer is not None:
        writer.release()

    print("========== SUMMARY ==========")
    print(f"[INFO] labels_all: {labels_all}")
    print(f"[INFO] Frames with >=1 label: {frames_with_labels}/{len(frame_paths)}")
    print(f"[INFO] Total YOLO lines written: {total_lines}")
    print(f"[INFO] unknown_label_skips: {unknown_label_count}")
    print(f"[INFO] no_trackid_skips: {no_trackid_count}")
    if writer_path is not None:
        print(f"[INFO] Debug video written: {writer_path}")
        print("[INFO] If Windows Photos can't play it, use VLC.")
    print("=============================")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, type=str)
    ap.add_argument("--out", required=True, type=str)
    ap.add_argument("--dino-weights", default=None, type=str)
    ap.add_argument("--max-frames", default=None, type=int)
    args = ap.parse_args()

    cfg = Config(
        frames_dir=Path(args.frames),
        out_root=Path(args.out),
        dino_weights=Path(args.dino_weights) if args.dino_weights else None,
        max_frames=args.max_frames
    )
    run(cfg)


if __name__ == "__main__":
    main()
