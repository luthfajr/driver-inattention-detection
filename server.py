"""
WebSocket Inference Server
FastAPI + WebSocket backend for real-time driver inattention detection.
Run with: uvicorn server:app --host 0.0.0.0 --port 8000
"""

import cv2
import base64
import asyncio
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

from core.detection_engine import DetectionEngine
from core.state_machine import DriverStateMachine
from core.overlay_renderer import render_frame
from core.alert_engine import AlertEngine
from core.risk_profiler import RiskProfiler

app = FastAPI()
engine = DetectionEngine("models/best_rtdetr.pt")


@app.websocket("/ws/webcam")
async def webcam_stream(websocket: WebSocket):
    await websocket.accept()
    print("Client connected")

    sm      = DriverStateMachine()
    alert   = AlertEngine()
    profiler = RiskProfiler()
    cap     = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            # Receive config from client (conf, iou thresholds)
            try:
                config = await asyncio.wait_for(
                    websocket.receive_json(), timeout=0.01
                )
                conf = config.get("conf", 0.5)
                iou  = config.get("iou", 0.45)
            except asyncio.TimeoutError:
                conf, iou = 0.5, 0.45

            # Run inference
            annotated, detected, _ = engine.infer(frame, conf=conf, iou=iou)
            state    = sm.update(detected)
            safe_pct = sm.safe_driving_percentage
            profiler.update(state)

            # Alerts
            if not state.is_safe:
                alert.beep(state.risk_level.name, active_class=state.active_class)
            else:
                alert.stop()

            # Draw HUD
            annotated = render_frame(annotated, state, safe_pct)

            # Encode frame to JPEG → base64 → send over WebSocket
            _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_b64 = base64.b64encode(buffer).decode("utf-8")

            # Send frame + state metadata
            await websocket.send_json({
                "frame":       frame_b64,
                "state":       state.state_label,
                "is_safe":     state.is_safe,
                "risk":        state.risk_level.name,
                "safe_pct":    round(safe_pct, 1),
                "det_ratio":   round(state.detection_ratio * 100, 0),
                "time_in_state": round(state.time_in_state, 1),
            })

            # Small async sleep to yield control — prevents blocking event loop
            await asyncio.sleep(0.01)

    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        cap.release()
        alert.stop()
        print("Camera released")


@app.get("/")
async def get():
    with open("templates/index.html", encoding="utf-8") as f:
        return HTMLResponse(f.read())