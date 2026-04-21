import cv2
import time
from ultralytics import YOLO

model = YOLO("models/best_yolo11n.engine")
cap = cv2.VideoCapture("videos/test_videos.mp4")

times = []
frame_idx = 0

while cap.isOpened() and frame_idx < 100:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1

    if frame_idx <= 10:
        model.predict(frame, imgsz=480, device=0, verbose=False)
        continue

    t0 = time.perf_counter()
    model.predict(frame, imgsz=480, device=0, verbose=False)
    elapsed = (time.perf_counter() - t0) * 1000
    times.append(elapsed)
    print(f"Frame {frame_idx}: {elapsed:.1f}ms")

cap.release()
import numpy as np
print(f"\nMean: {np.mean(times):.1f}ms | FPS: {1000/np.mean(times):.1f}")