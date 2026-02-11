import os
import time
import csv
from dataclasses import dataclass
from typing import Optional, Tuple, Deque
from collections import deque

import cv2
import torch
import numpy as np
from ultralytics import YOLO


# =============================================================================
# Utilities
# =============================================================================
def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def resize_to(img: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def fit_to_screen(img: np.ndarray, screen_w: int = 1920, screen_h: int = 1080) -> np.ndarray:
    """Resize keeping aspect ratio to fit inside screen_w x screen_h."""
    h, w = img.shape[:2]
    scale = min(screen_w / max(1, w), screen_h / max(1, h))
    nw, nh = int(w * scale), int(h * scale)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def put_text_outline(img, text, xy=(10, 30),
                     scale=0.9, thickness=2,
                     color=(255, 255, 255),
                     outline_color=(0, 0, 0),
                     outline_thickness=None):
    if outline_thickness is None:
        outline_thickness = max(1, thickness + 2)
    x, y = xy
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, outline_color, outline_thickness, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def put_text_box(img, text, xy=(10, 30),
                 scale=0.9, thickness=2,
                 text_color=(255, 255, 255),
                 box_color=(0, 0, 0),
                 box_alpha=0.45,
                 pad=6):
    x, y = xy
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)

    x1 = x - pad
    y1 = y - th - pad
    x2 = x + tw + pad
    y2 = y + baseline + pad

    H, W = img.shape[:2]
    x1 = int(clip(x1, 0, W - 1)); x2 = int(clip(x2, 0, W - 1))
    y1 = int(clip(y1, 0, H - 1)); y2 = int(clip(y2, 0, H - 1))

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, -1)
    cv2.addWeighted(overlay, box_alpha, img, 1.0 - box_alpha, 0, img)

    put_text_outline(img, text, (x, y), scale=scale, thickness=thickness,
                     color=text_color, outline_color=(0, 0, 0))


def compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    x_left = max(ax1, bx1)
    y_top = max(ay1, by1)
    x_right = min(ax2, bx2)
    y_bottom = min(ay2, by2)

    iw = max(0, x_right - x_left)
    ih = max(0, y_bottom - y_top)
    inter = iw * ih

    areaA = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    areaB = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = float(areaA + areaB - inter)
    if denom <= 1e-6:
        return 0.0
    return float(inter) / denom


# =============================================================================
# PID Controller
# =============================================================================
class PID:
    def __init__(self, kp: float, ki: float, kd: float,
                 out_min: Optional[float] = None, out_max: Optional[float] = None,
                 integral_limit: Optional[float] = None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.out_min = out_min
        self.out_max = out_max
        self.integral_limit = integral_limit
        self._integral = 0.0
        self._prev_err = None

    def reset(self):
        self._integral = 0.0
        self._prev_err = None

    def step(self, err: float, dt: float) -> float:
        if dt <= 0:
            dt = 1e-3

        derr = 0.0 if self._prev_err is None else (err - self._prev_err) / dt

        self._integral += err * dt
        if self.integral_limit is not None:
            self._integral = clip(self._integral, -self.integral_limit, self.integral_limit)

        out = self.kp * err + self.ki * self._integral + self.kd * derr
        if self.out_min is not None and self.out_max is not None:
            out = clip(out, self.out_min, self.out_max)

        self._prev_err = err
        return out


# =============================================================================
# Kalman Filter tracker
# =============================================================================
class TargetCenterKF:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.initialized = False

        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2e-1
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

    def init(self, x: float, y: float, dt: float):
        self._set_dt(dt)
        self.kf.statePost = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
        self.initialized = True

    def _set_dt(self, dt: float):
        self.kf.transitionMatrix = np.array([[1, 0, dt, 0],
                                             [0, 1, 0, dt],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], dtype=np.float32)

    def predict(self, dt: float) -> Tuple[float, float]:
        if not self.initialized:
            return 0.0, 0.0
        self._set_dt(dt)
        pred = self.kf.predict()
        return float(pred[0]), float(pred[1])

    def correct(self, x: float, y: float) -> Tuple[float, float]:
        meas = np.array([[np.float32(x)], [np.float32(y)]], dtype=np.float32)
        est = self.kf.correct(meas)
        return float(est[0]), float(est[1])


# =============================================================================
# Depth helpers
# =============================================================================
def depth_to_heatmap(depth_map: np.ndarray) -> np.ndarray:
    d_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(d_norm, cv2.COLORMAP_MAGMA)


def shrink_box(x1, y1, x2, y2, shrink: float) -> Tuple[int, int, int, int]:
    w = x2 - x1
    h = y2 - y1
    sx1 = int(x1 + shrink * w)
    sx2 = int(x2 - shrink * w)
    sy1 = int(y1 + shrink * h)
    sy2 = int(y2 - shrink * h)
    return sx1, sy1, sx2, sy2


def depth_stat_in_box(depth_map: np.ndarray,
                      x1: int, y1: int, x2: int, y2: int,
                      shrink: float = 0.30,
                      stat: str = "median") -> Optional[float]:
    H, W = depth_map.shape[:2]
    x1 = int(clip(x1, 0, W - 1)); x2 = int(clip(x2, 0, W - 1))
    y1 = int(clip(y1, 0, H - 1)); y2 = int(clip(y2, 0, H - 1))
    if x2 <= x1 or y2 <= y1:
        return None

    sx1, sy1, sx2, sy2 = shrink_box(x1, y1, x2, y2, shrink)
    sx1 = int(clip(sx1, 0, W - 1)); sx2 = int(clip(sx2, 0, W - 1))
    sy1 = int(clip(sy1, 0, H - 1)); sy2 = int(clip(sy2, 0, H - 1))
    if sx2 <= sx1 or sy2 <= sy1:
        return None

    roi = depth_map[sy1:sy2, sx1:sx2]
    if roi.size == 0:
        return None

    if stat == "mean":
        return float(np.mean(roi))
    if stat == "p90":
        return float(np.percentile(roi, 90))
    return float(np.median(roi))


# =============================================================================
# Config
# =============================================================================
@dataclass
class Config:
    weights_path: str
    source: object = 0

    # Detection
    conf_thresh: float = 0.35
    prefer_class_name: Optional[str] = None
    max_missed_frames: int = 20

    min_box_area_frac: float = 0.002
    max_box_area_frac: float = 0.80

    enable_target_lock: bool = True
    lock_iou_gate: float = 0.03
    unlock_after_missed: int = 12

    score_w_conf: float = 1.4
    score_w_iou: float = 1.2
    score_w_dist: float = 1.0
    score_w_prefer_cls: float = 0.6

    # MiDaS
    depth_roi_stat: str = "median"
    depth_roi_shrink: float = 0.30
    depth_ema_alpha: float = 0.30

    # IBVS
    yaw_deadband_px: int = 12
    yaw_pid_kp: float = 0.004
    yaw_pid_ki: float = 0.000
    yaw_pid_kd: float = 0.001
    yaw_rate_max: float = 1.0

    # Terminal threshold
    strike_mode: str = "adaptive"
    strike_inv_depth: float = 1400.0

    adaptive_window: int = 120
    adaptive_ref_percentile: float = 95.0
    adaptive_ratio: float = 0.92
    adaptive_min_thr: float = 300.0
    adaptive_min_samples: int = 40
    adaptive_warmup_frames: int = 30

    # Terminal hysteresis + robustness
    terminal_frames_required: int = 5              # ON debounce
    terminal_release_frames_required: int = 8      # OFF debounce
    terminal_release_ratio: float = 0.90           # must drop below this to release (hysteresis)
    terminal_hold_frames: int = 30                 # minimum hold time after ON

    terminal_min_conf: float = 0.45
    terminal_min_box_area_frac: float = 0.01

    terminal_trend_enable: bool = True
    terminal_trend_k: int = 8
    terminal_trend_min_gain: float = 2.0

    # Reset rules
    reset_on_long_miss: int = 20                   # if no target for N frames -> reset terminal
    reset_on_target_switch: bool = True            # if class changes while terminal -> reset
    reset_on_iou_drop: bool = True
    reset_iou_thr: float = 0.01

    # Forward
    fwd_pid_kp: float = 0.002
    fwd_pid_ki: float = 0.000
    fwd_pid_kd: float = 0.000
    vx_max: float = 1.0
    forward_only_when_centered: bool = True
    centered_tol_px: int = 25

    # Obstacle corridor
    corridor_w_frac: float = 0.55
    corridor_h_frac: float = 0.55
    corridor_y_start_frac: float = 0.25
    obstacle_percentile: float = 95.0
    obstacle_warn_inv_depth: float = 1100.0
    obstacle_critical_inv_depth: float = 1700.0
    avoid_yaw_rate: float = 0.35

    # Display
    display_mode: str = "grid2x2"
    tile_w: int = 960
    tile_h: int = 540

    fullscreen: bool = True
    screen_w: int = 1920
    screen_h: int = 1080
    fit_display_to_screen: bool = True

    hud_scale: float = 1.0
    hud_thickness: int = 2
    hud_box_alpha: float = 0.42
    show_big_terminal_banner: bool = True

    # Output
    print_hz: int = 10
    record_out_path: Optional[str] = None
    log_csv_path: Optional[str] = None
    autoscreenshot_dir: Optional[str] = None


# =============================================================================
# Target selection
# =============================================================================
def choose_target_box(
    boxes,
    W: int,
    H: int,
    kf_pred: Tuple[float, float],
    prefer_cls_id: Optional[int],
    last_locked_box: Optional[Tuple[int, int, int, int]],
    last_locked_cls: Optional[int],
    locked: bool,
    cfg: Config
) -> Optional[Tuple[int, int, int, int, float, int, float, float]]:
    if boxes is None or len(boxes) == 0:
        return None

    diag = (W * W + H * H) ** 0.5
    kx, ky = kf_pred

    img_area = float(W * H)
    min_area = cfg.min_box_area_frac * img_area
    max_area = cfg.max_box_area_frac * img_area

    candidates = []
    for b in boxes:
        c = float(b.conf[0]) if b.conf is not None else 0.0
        if c < cfg.conf_thresh:
            continue

        cid = int(b.cls[0]) if b.cls is not None else -1
        bx1, by1, bx2, by2 = map(int, b.xyxy[0].tolist())

        bw = max(0, bx2 - bx1)
        bh = max(0, by2 - by1)
        area = float(bw * bh)
        if area < min_area or area > max_area:
            continue

        bc_x = (bx1 + bx2) / 2.0
        bc_y = (by1 + by2) / 2.0

        dist = (((bc_x - kx) ** 2 + (bc_y - ky) ** 2) ** 0.5) / max(1e-6, diag)
        dist_score = 1.0 - clip(dist, 0.0, 1.0)

        iou = 0.0
        if last_locked_box is not None:
            iou = compute_iou((bx1, by1, bx2, by2), last_locked_box)

        prefer_bonus = 1.0 if (prefer_cls_id is not None and cid == prefer_cls_id) else 0.0

        class_consistency = 0.0
        if locked and last_locked_cls is not None and cid == last_locked_cls:
            class_consistency = 0.5

        score = (
            cfg.score_w_conf * c +
            cfg.score_w_iou * iou +
            cfg.score_w_dist * dist_score +
            cfg.score_w_prefer_cls * prefer_bonus +
            class_consistency
        )

        candidates.append((score, bx1, by1, bx2, by2, c, cid, bc_x, bc_y, iou))

    if not candidates:
        return None

    candidates.sort(key=lambda t: t[0], reverse=True)
    best = candidates[0]

    if locked and last_locked_box is not None:
        best_iou = best[9]
        if best_iou < cfg.lock_iou_gate:
            if best[5] < (cfg.conf_thresh + 0.20):
                return None

    _, x1, y1, x2, y2, conf, cls_id, cx, cy, _ = best
    return (x1, y1, x2, y2, conf, cls_id, cx, cy)


# =============================================================================
# Main runner
# =============================================================================
def run_research_hybrid(cfg: Config):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    print("Loading MiDaS_small...")
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas.to(device).eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform

    print(f"Loading YOLO weights: {cfg.weights_path}")
    yolo = YOLO(cfg.weights_path)

    prefer_cls_id = None
    if cfg.prefer_class_name is not None:
        name_to_id = {v: k for k, v in yolo.names.items()}
        prefer_cls_id = name_to_id.get(cfg.prefer_class_name, None)
        if prefer_cls_id is None:
            print(f"[WARN] prefer_class_name='{cfg.prefer_class_name}' not found. Using all classes.")
        else:
            print(f"Prefer class: {cfg.prefer_class_name} (id={prefer_cls_id})")

    cap = cv2.VideoCapture(cfg.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {cfg.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1:
        fps = 30.0
    dt_nominal = 1.0 / float(fps)

    writer = None
    if cfg.record_out_path:
        os.makedirs(os.path.dirname(cfg.record_out_path) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_w = cfg.tile_w * 2
        out_h = cfg.tile_h * 2
        writer = cv2.VideoWriter(cfg.record_out_path, fourcc, fps, (out_w, out_h))
        print(f"[REC] Writing composite to: {cfg.record_out_path} ({out_w}x{out_h}@{fps:.1f})")

    csv_f = None
    csv_w = None
    if cfg.log_csv_path:
        os.makedirs(os.path.dirname(cfg.log_csv_path) or ".", exist_ok=True)
        csv_f = open(cfg.log_csv_path, "w", newline="", encoding="utf-8")
        csv_w = csv.writer(csv_f)
        csv_w.writerow([
            "frame_idx", "t_sec",
            "has_target", "locked_target",
            "cls_id", "conf",
            "x1", "y1", "x2", "y2",
            "cx", "cy", "eyaw_px",
            "target_inv_depth", "target_inv_depth_ema",
            "strike_threshold_used", "proximity_ratio",
            "terminal_state", "terminal_on_counter", "terminal_off_counter", "terminal_hold_left",
            "corridor_inv_depth_pctl",
            "state_target", "state_safety",
            "yaw_rate_cmd", "vx_cmd",
            "avoid_suggestion"
        ])
        print(f"[CSV] Logging telemetry to: {cfg.log_csv_path}")

    if cfg.autoscreenshot_dir:
        os.makedirs(cfg.autoscreenshot_dir, exist_ok=True)

    kf = TargetCenterKF()
    yaw_pid = PID(cfg.yaw_pid_kp, cfg.yaw_pid_ki, cfg.yaw_pid_kd,
                  out_min=-cfg.yaw_rate_max, out_max=cfg.yaw_rate_max,
                  integral_limit=5000.0)
    fwd_pid = PID(cfg.fwd_pid_kp, cfg.fwd_pid_ki, cfg.fwd_pid_kd,
                  out_min=0.0, out_max=cfg.vx_max,
                  integral_limit=5000.0)

    missed = 0
    locked_target = False
    locked_box: Optional[Tuple[int, int, int, int]] = None
    locked_cls: Optional[int] = None

    target_depth_ema = None

    # Terminal state machine
    terminal_on_counter = 0
    terminal_off_counter = 0
    terminal_state = False
    terminal_hold_left = 0

    # Adaptive depth history
    depth_hist: Deque[float] = deque(maxlen=max(10, int(cfg.adaptive_window)))
    warmup_frames = 0

    last_print_t = 0.0
    print_period = 1.0 / max(1, int(cfg.print_hz))

    t0 = time.time()
    frame_idx = 0

    WIN_GRID = "Research View (2x2): RGB | Heatmap | Obstacle | Telemetry"
    cv2.namedWindow(WIN_GRID, cv2.WINDOW_NORMAL)
    if cfg.fullscreen:
        cv2.setWindowProperty(WIN_GRID, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_idx += 1

        H, W = frame_bgr.shape[:2]
        dt = dt_nominal

        # ------------------ MiDaS ------------------
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        input_batch = transform(img_rgb).to(device)

        with torch.no_grad():
            pred = midas(input_batch)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(H, W),
                mode="bicubic",
                align_corners=False
            ).squeeze()

        depth_map = pred.detach().cpu().numpy()
        heatmap = depth_to_heatmap(depth_map)

        # ------------------ YOLO -------------------
        results = yolo(frame_bgr, verbose=False)
        r0 = results[0] if results else None

        pred_cx, pred_cy = kf.predict(dt) if kf.initialized else (W / 2.0, H / 2.0)

        chosen = None
        if r0 is not None and r0.boxes is not None and len(r0.boxes) > 0:
            chosen = choose_target_box(
                boxes=r0.boxes,
                W=W, H=H,
                kf_pred=(pred_cx, pred_cy),
                prefer_cls_id=prefer_cls_id,
                last_locked_box=locked_box,
                last_locked_cls=locked_cls,
                locked=locked_target and cfg.enable_target_lock,
                cfg=cfg
            )

        has_target = False
        cls_id = -1
        conf = 0.0
        x1 = y1 = x2 = y2 = 0
        cx = cy = 0.0

        if chosen is not None:
            x1, y1, x2, y2, conf, cls_id, cx, cy = chosen
            has_target = True

        # ---------------- target lock ---------------
        if cfg.enable_target_lock:
            if has_target:
                if not locked_target:
                    locked_target = True
                    locked_box = (x1, y1, x2, y2)
                    locked_cls = cls_id
                else:
                    locked_box = (x1, y1, x2, y2)
                    locked_cls = cls_id
                missed = 0
            else:
                missed += 1
                if locked_target and missed >= cfg.unlock_after_missed:
                    locked_target = False
                    locked_box = None
                    locked_cls = None
                    missed = 0
        else:
            locked_target = False
            locked_box = None
            locked_cls = None
            missed = 0 if has_target else missed + 1

        # KF update/reset
        if has_target:
            if not kf.initialized:
                kf.init(cx, cy, dt)
            else:
                kf.correct(cx, cy)
        else:
            if missed > cfg.max_missed_frames:
                kf.initialized = False
                yaw_pid.reset()
                fwd_pid.reset()
                target_depth_ema = None

        kf_cx, kf_cy = (kf.predict(dt) if kf.initialized else (W / 2.0, H / 2.0))

        # ---------------- target depth --------------
        target_inv_depth = None
        if has_target:
            target_inv_depth = depth_stat_in_box(
                depth_map, x1, y1, x2, y2,
                shrink=cfg.depth_roi_shrink,
                stat=cfg.depth_roi_stat
            )

        if target_inv_depth is not None:
            if target_depth_ema is None:
                target_depth_ema = target_inv_depth
            else:
                a = cfg.depth_ema_alpha
                target_depth_ema = (1.0 - a) * target_depth_ema + a * target_inv_depth

        if has_target and (target_depth_ema is not None):
            depth_hist.append(float(target_depth_ema))

        # ---------------- robust strike thr ----------
        warmup_frames += 1
        if cfg.strike_mode.lower() == "adaptive":
            if len(depth_hist) >= cfg.adaptive_min_samples:
                ref = float(np.percentile(np.array(depth_hist, dtype=np.float32), cfg.adaptive_ref_percentile))
                strike_thr = max(cfg.adaptive_min_thr, cfg.adaptive_ratio * ref)
            else:
                ref = max(cfg.adaptive_min_thr, float(max(depth_hist)) if len(depth_hist) else cfg.adaptive_min_thr)
                strike_thr = max(cfg.adaptive_min_thr, cfg.adaptive_ratio * ref)
        else:
            strike_thr = float(cfg.strike_inv_depth)

        proximity_ratio = None
        if target_depth_ema is not None and strike_thr > 1e-6:
            proximity_ratio = float(target_depth_ema) / float(strike_thr)

        allow_terminal = True
        if cfg.strike_mode.lower() == "adaptive":
            allow_terminal = warmup_frames >= cfg.adaptive_warmup_frames and len(depth_hist) >= cfg.adaptive_min_samples

        # terminal gates
        box_area_frac = 0.0
        if has_target:
            box_area = max(0, (x2 - x1)) * max(0, (y2 - y1))
            box_area_frac = float(box_area) / max(1.0, float(W * H))

        trend_ok = True
        if cfg.terminal_trend_enable and len(depth_hist) >= 2 * cfg.terminal_trend_k:
            arr = np.array(depth_hist, dtype=np.float32)
            k = int(cfg.terminal_trend_k)
            last = float(np.mean(arr[-k:]))
            prev = float(np.mean(arr[-2 * k:-k]))
            trend_ok = (last - prev) >= float(cfg.terminal_trend_min_gain)

        terminal_on_condition = (
            allow_terminal and
            has_target and
            (target_depth_ema is not None) and
            (target_depth_ema >= strike_thr) and
            (conf >= cfg.terminal_min_conf) and
            (box_area_frac >= cfg.terminal_min_box_area_frac) and
            trend_ok
        )

        terminal_off_condition = (
            (not has_target) or
            (proximity_ratio is not None and proximity_ratio <= cfg.terminal_release_ratio)
        )

        # ---------------- terminal state machine (ROBUST) -----------
        # Reset triggers while terminal is on (simulate multiple runs in video)
        if terminal_state:
            # hold time prevents flicker
            terminal_hold_left = max(0, terminal_hold_left - 1)

            if cfg.reset_on_long_miss and (not has_target) and missed >= cfg.reset_on_long_miss:
                terminal_state = False
                terminal_on_counter = 0
                terminal_off_counter = 0
                terminal_hold_left = 0

            if cfg.reset_on_target_switch and has_target and locked_cls is not None and cls_id != locked_cls:
                terminal_state = False
                terminal_on_counter = 0
                terminal_off_counter = 0
                terminal_hold_left = 0

            if cfg.reset_on_iou_drop and locked_box is not None and has_target:
                iou_now = compute_iou((x1, y1, x2, y2), locked_box)
                if iou_now < cfg.reset_iou_thr:
                    terminal_state = False
                    terminal_on_counter = 0
                    terminal_off_counter = 0
                    terminal_hold_left = 0

        # ON logic
        if not terminal_state:
            if terminal_on_condition:
                terminal_on_counter += 1
            else:
                terminal_on_counter = 0

            if terminal_on_counter >= cfg.terminal_frames_required:
                terminal_state = True
                terminal_hold_left = cfg.terminal_hold_frames
                terminal_off_counter = 0
                terminal_on_counter = cfg.terminal_frames_required
        else:
            # OFF logic (only after hold)
            if terminal_hold_left == 0:
                if terminal_off_condition:
                    terminal_off_counter += 1
                else:
                    terminal_off_counter = 0

                if terminal_off_counter >= cfg.terminal_release_frames_required:
                    terminal_state = False
                    terminal_on_counter = 0
                    terminal_off_counter = 0
                    terminal_hold_left = 0

        # ---------------- obstacle corridor ------------------------
        cw = int(W * cfg.corridor_w_frac)
        ch = int(H * cfg.corridor_h_frac)
        corr_x1 = int((W - cw) / 2)
        corr_x2 = corr_x1 + cw
        corr_y1 = int(H * cfg.corridor_y_start_frac)
        corr_y2 = int(min(H, corr_y1 + ch))

        corridor = depth_map[corr_y1:corr_y2, corr_x1:corr_x2].copy()

        if has_target:
            ex1 = int(clip(x1 - corr_x1, 0, corridor.shape[1] - 1))
            ex2 = int(clip(x2 - corr_x1, 0, corridor.shape[1] - 1))
            ey1 = int(clip(y1 - corr_y1, 0, corridor.shape[0] - 1))
            ey2 = int(clip(y2 - corr_y1, 0, corridor.shape[0] - 1))
            if ex2 > ex1 and ey2 > ey1:
                corridor[ey1:ey2, ex1:ex2] = -1e9

        valid = corridor[corridor > -1e8]
        corridor_pctl = float(np.percentile(valid, cfg.obstacle_percentile)) if valid.size > 0 else 0.0

        near_mask = (corridor > cfg.obstacle_warn_inv_depth).astype(np.uint8) * 255
        near_mask = cv2.medianBlur(near_mask, 5)

        mid = near_mask.shape[1] // 2
        left_count = int(np.count_nonzero(near_mask[:, :mid]))
        right_count = int(np.count_nonzero(near_mask[:, mid:]))

        avoid_suggestion = "NONE"
        if left_count > right_count * 1.10:
            avoid_suggestion = "AVOID_RIGHT"
        elif right_count > left_count * 1.10:
            avoid_suggestion = "AVOID_LEFT"

        if corridor_pctl >= cfg.obstacle_critical_inv_depth:
            safety_state = "COLLISION_CRITICAL"
        elif corridor_pctl >= cfg.obstacle_warn_inv_depth:
            safety_state = "OBSTACLE_CLOSE"
        else:
            safety_state = "CLEAR"

        # ---------------- IBVS control ----------------------------
        state_target = "NO_TARGET"
        yaw_rate_cmd = 0.0
        vx_cmd = 0.0
        eyaw_px = 0.0

        if has_target:
            state_target = "TRACKING"
            uc = W / 2.0
            eyaw_px = uc - cx

            if abs(eyaw_px) <= cfg.yaw_deadband_px:
                yaw_rate_cmd = 0.0
            else:
                yaw_rate_cmd = yaw_pid.step(eyaw_px, dt)

            if terminal_state:
                state_target = "TERMINAL_MANEUVER"
                vx_cmd = 0.0
            else:
                if target_depth_ema is None:
                    vx_cmd = 0.0
                else:
                    e_dist_inv = strike_thr - float(target_depth_ema)
                    vx_cmd = fwd_pid.step(e_dist_inv, dt)
                    vx_cmd = clip(vx_cmd, 0.0, cfg.vx_max)

                if cfg.forward_only_when_centered and abs(eyaw_px) > cfg.centered_tol_px:
                    vx_cmd = 0.0
        else:
            state_target = "SEARCH"
            yaw_rate_cmd = 0.25
            vx_cmd = 0.0

        if safety_state == "COLLISION_CRITICAL":
            yaw_rate_cmd = 0.0
            vx_cmd = 0.0
        elif safety_state == "OBSTACLE_CLOSE":
            vx_cmd = 0.0
            if avoid_suggestion == "AVOID_LEFT":
                yaw_rate_cmd = +cfg.avoid_yaw_rate
            elif avoid_suggestion == "AVOID_RIGHT":
                yaw_rate_cmd = -cfg.avoid_yaw_rate
            else:
                yaw_rate_cmd = 0.0

        if yaw_rate_cmd > 0.05:
            yaw_cmd_txt = "YAW_LEFT"
        elif yaw_rate_cmd < -0.05:
            yaw_cmd_txt = "YAW_RIGHT"
        else:
            yaw_cmd_txt = "YAW_HOLD"

        fwd_cmd_txt = "FORWARD" if vx_cmd > 0.02 else "STOP/HOVER"

        # ---------------- Visualization ---------------------------
        panel_rgb = frame_bgr.copy()
        cv2.line(panel_rgb, (W // 2, 0), (W // 2, H), (255, 255, 255), 3)

        if has_target:
            cv2.rectangle(panel_rgb, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.circle(panel_rgb, (int(cx), int(cy)), 7, (0, 0, 255), -1)
            cv2.circle(panel_rgb, (int(kf_cx), int(kf_cy)), 10, (255, 0, 0), 3)

            label = yolo.names.get(cls_id, str(cls_id))
            lock_txt = "LOCKED" if locked_target else "UNLOCKED"
            put_text_box(panel_rgb, f"{label}  conf={conf:.2f}  [{lock_txt}]",
                         (20, 45), scale=cfg.hud_scale, thickness=cfg.hud_thickness,
                         text_color=(0, 255, 0), box_alpha=cfg.hud_box_alpha)

            if target_depth_ema is not None:
                put_text_box(panel_rgb,
                             f"invDepth(target)={target_depth_ema:.1f}  stop@{strike_thr:.1f} ({cfg.strike_mode})",
                             (20, 85), scale=cfg.hud_scale * 0.95, thickness=cfg.hud_thickness,
                             text_color=(0, 255, 255), box_alpha=cfg.hud_box_alpha)

            put_text_box(panel_rgb,
                         f"eyaw={eyaw_px:+.1f}px | {yaw_cmd_txt}  ω={yaw_rate_cmd:+.2f}",
                         (20, 125), scale=cfg.hud_scale * 0.95, thickness=cfg.hud_thickness,
                         text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)

            if proximity_ratio is not None:
                put_text_box(panel_rgb,
                             f"proximity ratio={proximity_ratio:.2f}  (>=1.00 => TERMINAL)",
                             (20, 165), scale=cfg.hud_scale * 0.90, thickness=cfg.hud_thickness,
                             text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)
        else:
            put_text_box(panel_rgb, "NO TARGET", (20, 45),
                         scale=cfg.hud_scale * 1.1, thickness=cfg.hud_thickness + 1,
                         text_color=(0, 0, 255), box_alpha=cfg.hud_box_alpha)

        safe_color = (0, 255, 0) if safety_state == "CLEAR" else (0, 255, 255) if safety_state == "OBSTACLE_CLOSE" else (0, 0, 255)
        put_text_box(panel_rgb, f"SAFETY={safety_state} | {avoid_suggestion}", (20, 205),
                     scale=cfg.hud_scale * 0.95, thickness=cfg.hud_thickness,
                     text_color=safe_color, box_alpha=cfg.hud_box_alpha)

        put_text_box(panel_rgb, f"CMD: {yaw_cmd_txt} | {fwd_cmd_txt}", (20, 245),
                     scale=cfg.hud_scale, thickness=cfg.hud_thickness,
                     text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)

        if cfg.show_big_terminal_banner and terminal_state:
            cv2.rectangle(panel_rgb, (0, int(H * 0.40)), (W, int(H * 0.60)), (0, 0, 0), -1)
            put_text_outline(panel_rgb, "TERMINAL PROXIMITY REACHED", (int(W * 0.06), int(H * 0.52)),
                             scale=1.6, thickness=4, color=(0, 0, 255))
            put_text_box(panel_rgb,
                         f"hold={terminal_hold_left} | off_cnt={terminal_off_counter}/{cfg.terminal_release_frames_required} | release_ratio={cfg.terminal_release_ratio:.2f}",
                         (20, int(H * 0.62)),
                         scale=cfg.hud_scale * 0.85, thickness=cfg.hud_thickness,
                         text_color=(255, 255, 255), box_alpha=0.55)

        panel_heat = heatmap.copy()
        cv2.rectangle(panel_heat, (corr_x1, corr_y1), (corr_x2, corr_y2), (255, 255, 255), 3)
        put_text_box(panel_heat, "MiDaS inverse-depth heatmap", (20, 45),
                     scale=cfg.hud_scale, thickness=cfg.hud_thickness,
                     text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)
        put_text_box(panel_heat, f"corridor p{cfg.obstacle_percentile:.0f}={corridor_pctl:.1f}", (20, 85),
                     scale=cfg.hud_scale, thickness=cfg.hud_thickness,
                     text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)
        if has_target:
            cv2.rectangle(panel_heat, (x1, y1), (x2, y2), (0, 255, 0), 3)

        panel_obs = np.zeros_like(frame_bgr)
        corr_vis = cv2.cvtColor(near_mask, cv2.COLOR_GRAY2BGR)
        panel_obs[corr_y1:corr_y2, corr_x1:corr_x2] = corr_vis
        cv2.rectangle(panel_obs, (corr_x1, corr_y1), (corr_x2, corr_y2), (255, 255, 255), 3)
        cv2.line(panel_obs, ((corr_x1 + corr_x2) // 2, corr_y1),
                 ((corr_x1 + corr_x2) // 2, corr_y2), (255, 255, 255), 3)

        put_text_box(panel_obs, "Obstacle proximity (depth-based corridor)", (20, 45),
                     scale=cfg.hud_scale, thickness=cfg.hud_thickness,
                     text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)
        put_text_box(panel_obs, f"left_px={left_count} | right_px={right_count}", (20, 85),
                     scale=cfg.hud_scale, thickness=cfg.hud_thickness,
                     text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)
        put_text_box(panel_obs, f"safety={safety_state} | {avoid_suggestion}", (20, 125),
                     scale=cfg.hud_scale, thickness=cfg.hud_thickness,
                     text_color=safe_color, box_alpha=cfg.hud_box_alpha)

        panel_tel = np.zeros_like(frame_bgr)
        put_text_box(panel_tel, "Telemetry", (20, 45),
                     scale=cfg.hud_scale * 1.1, thickness=cfg.hud_thickness + 1,
                     text_color=(255, 255, 255), box_alpha=cfg.hud_box_alpha)

        # simple telemetry text block (keeps your 2x2 but readable)
        put_text_box(panel_tel, f"terminal={terminal_state} on_cnt={terminal_on_counter}/{cfg.terminal_frames_required} "
                                f"off_cnt={terminal_off_counter}/{cfg.terminal_release_frames_required} hold={terminal_hold_left}",
                     (20, 95), scale=cfg.hud_scale * 0.9, thickness=cfg.hud_thickness,
                     text_color=(0, 0, 255) if terminal_state else (255, 255, 255),
                     box_alpha=cfg.hud_box_alpha)

        # Compose
        a = resize_to(panel_rgb, cfg.tile_w, cfg.tile_h)
        b = resize_to(panel_heat, cfg.tile_w, cfg.tile_h)
        c = resize_to(panel_obs, cfg.tile_w, cfg.tile_h)
        d = resize_to(panel_tel, cfg.tile_w, cfg.tile_h)
        composite = cv2.vconcat([cv2.hconcat([a, b]), cv2.hconcat([c, d])])

        now = time.time()
        if now - last_print_t >= print_period:
            last_print_t = now
            t_sec = now - t0
            ratio_txt = "N/A" if proximity_ratio is None else f"{proximity_ratio:.2f}"
            print(
                f"[{frame_idx:06d} t={t_sec:7.2f}] "
                f"target={state_target:<16} term={int(terminal_state)} hold={terminal_hold_left:<3} "
                f"ratio={ratio_txt:<5} thr={strike_thr:7.1f} "
                f"conf={conf:.2f} eyaw={eyaw_px:+7.1f}px "
                f"safety={safety_state:<18} cmd={yaw_cmd_txt:<8} vx={vx_cmd:.2f}  {avoid_suggestion}",
                end="\r", flush=True
            )

        if writer is not None:
            writer.write(composite)

        if csv_w is not None:
            t_sec = time.time() - t0
            csv_w.writerow([
                frame_idx, f"{t_sec:.3f}",
                int(has_target), int(locked_target),
                cls_id, f"{conf:.4f}",
                x1, y1, x2, y2,
                f"{cx:.2f}", f"{cy:.2f}", f"{eyaw_px:.2f}",
                "" if target_inv_depth is None else f"{target_inv_depth:.3f}",
                "" if target_depth_ema is None else f"{target_depth_ema:.3f}",
                f"{strike_thr:.3f}",
                "" if proximity_ratio is None else f"{proximity_ratio:.4f}",
                int(terminal_state), terminal_on_counter, terminal_off_counter, terminal_hold_left,
                f"{corridor_pctl:.3f}",
                state_target, safety_state,
                f"{yaw_rate_cmd:.4f}", f"{vx_cmd:.4f}",
                avoid_suggestion
            ])

        disp = composite
        if cfg.fit_display_to_screen:
            disp = fit_to_screen(disp, cfg.screen_w, cfg.screen_h)
        cv2.imshow(WIN_GRID, disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            out_fn = f"screenshot_{frame_idx:06d}.png"
            if cfg.autoscreenshot_dir:
                out_fn = os.path.join(cfg.autoscreenshot_dir, out_fn)
            cv2.imwrite(out_fn, composite)

    print("\nDone.")
    cap.release()
    if writer is not None:
        writer.release()
    if csv_f is not None:
        csv_f.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cfg = Config(
        weights_path=r"C:\Users\Srijon\Documents\Thesis\runs\detect\military-vehicles-yolo26n\weights\best.pt",
        source=r"test\Untitled video - Made with Clipchamp.mp4",

        record_out_path="composite_out.mp4",
        log_csv_path="telemetry.csv",
        autoscreenshot_dir="shots",

        display_mode="grid2x2",
        fullscreen=True,
        screen_w=1920,
        screen_h=1080,
        fit_display_to_screen=True,

        tile_w=960,
        tile_h=540,

        conf_thresh=0.35,

        strike_mode="adaptive",
        adaptive_window=120,
        adaptive_ref_percentile=95.0,
        adaptive_ratio=0.92,
        adaptive_min_thr=300.0,
        adaptive_min_samples=40,
        adaptive_warmup_frames=30,

        terminal_frames_required=5,
        terminal_release_frames_required=8,
        terminal_release_ratio=0.90,
        terminal_hold_frames=30,

        terminal_min_conf=0.45,
        terminal_min_box_area_frac=0.01,

        terminal_trend_enable=True,
        terminal_trend_k=8,
        terminal_trend_min_gain=2.0,
    )

    run_research_hybrid(cfg)
