"""
Model Comparison: YOLO11n vs RT-DETR
Benchmarks: inference speed, FPS, mAP, model size, memory usage
"""

import time
import torch
import numpy as np
import cv2
import os
from ultralytics import YOLO, RTDETR
from pathlib import Path


# ── Config ──────────────────────────────────────────────────────────────────
YOLO_PT      = "../models/best_yolo11n.pt"
RTDETR_PT    = "../models/best_rtdetr.pt"
DATA_YAML    = "dataset/data.yaml"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
IMGSZ        = 640
WARMUP_RUNS  = 20    # discard first N runs (GPU warm-up)
BENCH_RUNS   = 200   # runs to average over
# ────────────────────────────────────────────────────────────────────────────


def get_model_size_mb(path: str) -> float:
    return Path(path).stat().st_size / (1024 ** 2)


def get_param_count(model) -> int:
    return sum(p.numel() for p in model.model.parameters())


def measure_inference_speed(model, imgsz: int = 640, runs: int = BENCH_RUNS, warmup: int = WARMUP_RUNS) -> dict:
    """
    Measure inference latency properly:
    - Uses CUDA events for GPU timing (more accurate than time.perf_counter for GPU)
    - Warm-up runs excluded
    - Returns mean, std, min, max latency + FPS
    """
    dummy = torch.zeros(1, 3, imgsz, imgsz).to(DEVICE)
    latencies = []

    if DEVICE == "cuda":
        starter = torch.cuda.Event(enable_timing=True)
        ender   = torch.cuda.Event(enable_timing=True)

    # Warm-up
    for _ in range(warmup):
        _ = model.model(dummy)

    torch.cuda.synchronize() if DEVICE == "cuda" else None

    # Benchmark
    for _ in range(runs):
        if DEVICE == "cuda":
            starter.record()
            with torch.no_grad():
                _ = model.model(dummy)
            ender.record()
            torch.cuda.synchronize()
            latencies.append(starter.elapsed_time(ender))  # milliseconds
        else:
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model.model(dummy)
            latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    return {
        "mean_ms":  round(float(np.mean(latencies)), 2),
        "std_ms":   round(float(np.std(latencies)), 2),
        "min_ms":   round(float(np.min(latencies)), 2),
        "max_ms":   round(float(np.max(latencies)), 2),
        "fps":      round(1000 / float(np.mean(latencies)), 1),
    }


def measure_gpu_memory(model, imgsz: int = 640) -> dict:
    """Peak VRAM usage during a single forward pass."""
    if DEVICE != "cuda":
        return {"peak_vram_mb": "N/A (CPU)"}

    torch.cuda.reset_peak_memory_stats()
    dummy = torch.zeros(1, 3, imgsz, imgsz).to(DEVICE)
    with torch.no_grad():
        _ = model.model(dummy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return {"peak_vram_mb": round(peak, 1)}


def run_validation(model, data_yaml: str, imgsz: int = 640) -> dict:
    """Run official Ultralytics validation to get mAP metrics."""
    metrics = model.val(data=data_yaml, split='test', imgsz=imgsz, device=DEVICE, verbose=False)
    return {
        "mAP50":    round(metrics.box.map50, 4),
        "mAP50-95": round(metrics.box.map,   4),
        "precision": round(metrics.box.mp,   4),
        "recall":    round(metrics.box.mr,   4),
        # Per-class AP50
        "per_class_AP50": {
            name: round(float(ap), 4)
            for name, ap in zip(metrics.names.values(), metrics.box.ap50)
        }
    }


def benchmark_on_real_video(model, video_path: str, max_frames: int = 300) -> dict:
    """
    Real-world FPS test using actual video frames —
    more realistic than synthetic tensors.
    """
    cap = cv2.VideoCapture(video_path)
    times = []
    frame_count = 0

    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count <= 10:  # skip first 10 as warm-up
            _ = model.predict(frame, imgsz=IMGSZ, device=DEVICE, verbose=False)
            continue

        t0 = time.perf_counter()
        _ = model.predict(frame, imgsz=IMGSZ, device=DEVICE, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)

    cap.release()
    times = np.array(times)
    return {
        "real_mean_ms": round(float(np.mean(times)), 2),
        "real_fps":     round(1000 / float(np.mean(times)), 1),
        "frames_tested": frame_count,
    }

def save_comparison_video(
    yolo_model,
    rtdetr_model,
    video_path: str,
    output_path: str = "comparison_output.mp4",
    max_frames: int = None,   # None = process entire video
):
    """
    Side-by-side comparison video: LEFT = YOLO11n, RIGHT = RT-DETR.
    Shows bounding boxes, class labels, confidence, and per-frame latency.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return

    orig_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit   = max_frames if max_frames else total

    # Each model gets half the output width
    out_w = orig_w * 2
    out_h = orig_h + 40   # extra 40px bottom bar for stats

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, src_fps, (out_w, out_h))

    YOLO_COLOR   = (76,  155, 232)   # blue  (BGR)
    RTDETR_COLOR = (86,  197, 150)   # green (BGR)
    BG_COLOR     = (30,  30,  45)

    def run_and_annotate(model, frame, color):
        """Run inference and draw boxes. Returns annotated frame + latency ms."""
        t0 = time.perf_counter()
        results = model.predict(frame, imgsz=IMGSZ, device=DEVICE,
                                conf=0.25, verbose=False)
        latency = (time.perf_counter() - t0) * 1000

        out = frame.copy()
        result = results[0]

        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                label  = f"{result.names[cls_id]} {conf:.2f}"

                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                cv2.putText(out, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        return out, latency

    def draw_label_bar(frame, text, color, side="LEFT"):
        """Draw model name banner at top of frame."""
        cv2.rectangle(frame, (0, 0), (orig_w, 32), (20, 20, 35), -1)
        cv2.putText(frame, text, (10, 22),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 1, cv2.LINE_AA)

    def draw_bottom_bar(combined, yolo_ms, rtdetr_ms, frame_idx):
        """Stats bar spanning full width at the bottom."""
        bar_y = orig_h
        cv2.rectangle(combined, (0, bar_y), (out_w, out_h), BG_COLOR, -1)

        # YOLO stats (left)
        yolo_fps = 1000 / yolo_ms if yolo_ms > 0 else 0
        cv2.putText(combined,
                    f"YOLO11n  |  {yolo_ms:.1f} ms  |  {yolo_fps:.1f} FPS",
                    (10, bar_y + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, YOLO_COLOR, 1, cv2.LINE_AA)

        # RT-DETR stats (right)
        rtdetr_fps = 1000 / rtdetr_ms if rtdetr_ms > 0 else 0
        text = f"RT-DETR-L  |  {rtdetr_ms:.1f} ms  |  {rtdetr_fps:.1f} FPS"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
        cv2.putText(combined, text,
                    (out_w - tw - 10, bar_y + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, RTDETR_COLOR, 1, cv2.LINE_AA)

        # Frame counter center
        fc_text = f"Frame {frame_idx}/{limit}"
        (fw, _), _ = cv2.getTextSize(fc_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(combined, fc_text,
                    ((out_w - fw) // 2, bar_y + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

        # Divider line between left and right panels
        cv2.line(combined, (orig_w, 0), (orig_w, out_h), (80, 80, 80), 1)

    print(f"\nRendering comparison video → {output_path}")
    print(f"Resolution: {out_w}x{out_h} | FPS: {src_fps} | Frames: {limit}\n")

    frame_idx = 0
    yolo_times   = []
    rtdetr_times = []

    while cap.isOpened() and frame_idx < limit:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        yolo_frame,   yolo_ms   = run_and_annotate(yolo_model,   frame, YOLO_COLOR)
        rtdetr_frame, rtdetr_ms = run_and_annotate(rtdetr_model, frame, RTDETR_COLOR)

        yolo_times.append(yolo_ms)
        rtdetr_times.append(rtdetr_ms)

        # Model name banners
        draw_label_bar(yolo_frame,
                       f"YOLO11n", YOLO_COLOR)
        draw_label_bar(rtdetr_frame,
                       f"RT-DETR-L", RTDETR_COLOR)

        # Stitch side by side
        combined = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        combined[:orig_h, :orig_w]       = yolo_frame
        combined[:orig_h, orig_w:out_w]  = rtdetr_frame

        draw_bottom_bar(combined, yolo_ms, rtdetr_ms, frame_idx)
        writer.write(combined)

        if frame_idx % 30 == 0 or frame_idx == 1:
            print(f"  Frame {frame_idx:>5}/{limit} | "
                  f"YOLO: {yolo_ms:5.1f}ms | RT-DETR: {rtdetr_ms:5.1f}ms")

    cap.release()
    writer.release()

    avg_y = np.mean(yolo_times)
    avg_r = np.mean(rtdetr_times)
    print(f"\n✅ Saved: {output_path}")
    print(f"   YOLO11n   avg latency: {avg_y:.1f}ms ({1000/avg_y:.1f} FPS)")
    print(f"   RT-DETR-L avg latency: {avg_r:.1f}ms ({1000/avg_r:.1f} FPS)")

def print_comparison(yolo_results: dict, rtdetr_results: dict):
    """Pretty-print a side-by-side comparison table."""
    BOLD  = "\033[1m"
    GREEN = "\033[92m"
    RED   = "\033[91m"
    RESET = "\033[0m"

    def winner(a, b, higher_is_better=True):
        if isinstance(a, str) or isinstance(b, str):
            return "", ""
        if higher_is_better:
            return (GREEN, RED) if a > b else (RED, GREEN)
        else:
            return (GREEN, RED) if a < b else (RED, GREEN)

    print("\n" + "="*70)
    print(f"{'METRIC':<30} {'YOLO11n':>15} {'RT-DETR-L':>15}")
    print("="*70)

    metrics = [
        # (label, yolo_key_path, rtdetr_key_path, higher_is_better)
        ("Model Size (MB)",      "size_mb",        "size_mb",        False),
        ("Parameters (M)",       "params_M",       "params_M",       False),
        ("Latency Mean (ms)",    "speed.mean_ms",  "speed.mean_ms",  False),
        ("Latency Std (ms)",     "speed.std_ms",   "speed.std_ms",   False),
        ("Throughput (FPS)",     "speed.fps",      "speed.fps",      True),
        ("Peak VRAM (MB)",       "vram.peak_vram_mb", "vram.peak_vram_mb", False),
        ("mAP50",                "val.mAP50",      "val.mAP50",      True),
        ("mAP50-95",             "val.mAP50-95",   "val.mAP50-95",   True),
        ("Precision",            "val.precision",  "val.precision",  True),
        ("Recall",               "val.recall",     "val.recall",     True),
        ("Real-world FPS",       "real.real_fps",  "real.real_fps",  True),
    ]

    def get_nested(d, key):
        parts = key.split(".")
        for p in parts:
            d = d.get(p, "N/A")
            if d == "N/A":
                return "N/A"
        return d

    for label, ykey, rkey in [(m[0], m[1], m[2]) for m in metrics]:
        yval = get_nested(yolo_results, ykey)
        rval = get_nested(rtdetr_results, rkey)
        higher = next((m[3] for m in metrics if m[0] == label), True)
        yc, rc = winner(yval, rval, higher)
        ystr = f"{yval}" if isinstance(yval, str) else f"{yval}"
        rstr = f"{rval}" if isinstance(rval, str) else f"{rval}"
        print(f"{label:<30} {yc}{ystr:>15}{RESET} {rc}{rstr:>15}{RESET}")

    print("="*70)

    # Per-class AP breakdown
    print(f"\n{'Per-Class AP50':<30} {'YOLO11n':>15} {'RT-DETR-L':>15}")
    print("-"*70)
    y_ap = yolo_results.get("val", {}).get("per_class_AP50", {})
    r_ap = rtdetr_results.get("val", {}).get("per_class_AP50", {})
    all_classes = sorted(set(list(y_ap.keys()) + list(r_ap.keys())))
    for cls in all_classes:
        yv = y_ap.get(cls, "N/A")
        rv = r_ap.get(cls, "N/A")
        yc, rc = winner(yv, rv, True)
        print(f"  {cls:<28} {yc}{str(yv):>15}{RESET} {rc}{str(rv):>15}{RESET}")
    print("="*70)


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading models...")
    yolo   = YOLO(YOLO_PT)
    rtdetr = RTDETR(RTDETR_PT)

    for m in [yolo, rtdetr]:
        m.to(DEVICE)

    print(f"\nDevice: {DEVICE.upper()}")
    print(f"Image size: {IMGSZ}x{IMGSZ}")
    print(f"Benchmark runs: {BENCH_RUNS} (after {WARMUP_RUNS} warm-up)\n")

    # ── YOLO ──
    print("Benchmarking YOLO11n...")
    yolo_results = {
        "size_mb":  get_model_size_mb(YOLO_PT),
        "params_M": round(get_param_count(yolo) / 1e6, 2),
        "speed":    measure_inference_speed(yolo),
        "vram":     measure_gpu_memory(yolo),
        "val":      run_validation(yolo, DATA_YAML),
    }

    # ── RT-DETR ──
    print("Benchmarking RT-DETR-L...")
    rtdetr_results = {
        "size_mb":  get_model_size_mb(RTDETR_PT),
        "params_M": round(get_param_count(rtdetr) / 1e6, 2),
        "speed":    measure_inference_speed(rtdetr),
        "vram":     measure_gpu_memory(rtdetr),
        "val":      run_validation(rtdetr, DATA_YAML),
    }

    # ── Optional: real video benchmark ──
    # Uncomment and set path to a real driving video
    #VIDEO_PATH = "../videos/test_videos.mp4"
    #if os.path.exists(VIDEO_PATH):
    #    print("Running real-video benchmark...")
    #    yolo_results["real"]   = benchmark_on_real_video(yolo, VIDEO_PATH)
    #    rtdetr_results["real"] = benchmark_on_real_video(rtdetr, VIDEO_PATH)
    #    save_comparison_video(
    #        yolo,
    #        rtdetr,
    #        video_path=VIDEO_PATH,
    #        output_path="../outputs/comparison_output.mp4",
    #        max_frames=None,    # set e.g. 300 to only process first 300 frames
    #    )  

    print_comparison(yolo_results, rtdetr_results)

    # Save results to file
    import json
    with open("../outputs/comparison_results.json", "w") as f:
        json.dump({"yolo11n": yolo_results, "rtdetr_l": rtdetr_results}, f, indent=2)
    print("\n✅ Results saved to ../outputs/comparison_results.json")