"""
Driver Inattention Detection System
Streamlit App — Main Entry Point

Run with:
    streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import streamlit as st
import tempfile
import time
import queue
from pathlib import Path

from core.detection_engine import DetectionEngine
from core.state_machine import DriverStateMachine, CLASS_CONFIG
from core.overlay_renderer import render_frame
from core.alert_engine import AlertEngine
from core.risk_profiler import RiskProfiler


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Driver Inattention Detection System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: #1c1f26;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 4px 0;
        border-left: 4px solid #00c853;
    }
    .danger-card { border-left-color: #f44336 !important; }
    .warn-card   { border-left-color: #ff9800 !important; }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
    }
    div[data-testid="stSidebarContent"] { background: #151820; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

def _init_session():
    defaults = {
        "engine": None,
        "alert": AlertEngine(),
        "running": False,
        "sm": DriverStateMachine(),
        "frame_count": 0,
        "model_path": "best_rtdetr.pt",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/car.png", width=60)
    st.title("Driver Inattention Detection System")
    st.caption("By: Muhammad Luthfi Fajrian")
    st.divider()

    st.subheader("⚙️ Model Settings")
    model_path = st.text_input("Model path", value="models/best_rtdetr.pt", help="Path to your trained RT-DETR .pt file")

    st.subheader("🎚️ Inference Thresholds")
    conf_thresh = st.slider("Confidence Threshold", 0.10, 0.95, 0.40, 0.05,
                             help="Minimum confidence to count a detection")
    iou_thresh  = st.slider("IoU Threshold",         0.10, 0.95, 0.40, 0.05,
                             help="Non-maximum suppression IoU threshold")

    st.subheader("🔔 Alert Settings")
    audio_enabled = st.toggle("Enable Audio Alerts", value=True)
    if not st.session_state.alert.is_available:
        st.warning("⚠️ sounddevice not installed. Audio alerts disabled.\n\n`pip install sounddevice`")

    st.subheader("📷 Webcam Settings")
    webcam_fps_limit = st.slider("Webcam FPS Limit", 5, 30, 15,
                                  help="Limit webcam processing rate to reduce CPU/GPU load")
    skip_frames = st.slider("Frame Skip (video)", 0, 5, 1,
                              help="Process every N+1 frames for video (0 = process all)")

    st.divider()
    st.subheader("📊 Class Reference")
    for cls, cfg in CLASS_CONFIG.items():
        risk = cfg["risk"]
        color_hex = "#{:02x}{:02x}{:02x}".format(*cfg["color"])
        st.markdown(
            f'<span style="color:{color_hex}">■</span> **{cls}** — {cfg["state_label"]}',
            unsafe_allow_html=True
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def load_engine(path: str) -> DetectionEngine:
    return DetectionEngine(path)


def get_engine() -> DetectionEngine:
    return load_engine(model_path)


def frame_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_for_display(frame: np.ndarray, max_width: int = 900) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_LINEAR)
    return frame


def state_color_hex(state) -> str:
    r, g, b = state.color
    return "#{:02x}{:02x}{:02x}".format(r, g, b)


def render_stats_panel(state, safe_pct: float, frame_count: int):
    """Render the right-panel stats."""
    col_safe, col_risk = st.columns(2)

    safe_label = "✅ SAFE" if state.is_safe else "🚨 DANGER"
    risk_name = state.risk_level.name

    with col_safe:
        card_class = "metric-card" if state.is_safe else "metric-card danger-card"
        st.markdown(f"""
        <div class="{card_class}">
            <div style="font-size:11px;color:#888;font-weight:600;text-transform:uppercase;">Driver State</div>
            <div style="font-size:20px;font-weight:700;color:{state_color_hex(state)};margin-top:4px;">{safe_label}</div>
            <div style="font-size:12px;color:#aaa;margin-top:2px;">{state.state_label}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_risk:
        st.markdown(f"""
        <div class="metric-card {'danger-card' if not state.is_safe else ''}">
            <div style="font-size:11px;color:#888;font-weight:600;text-transform:uppercase;">Risk Level</div>
            <div style="font-size:20px;font-weight:700;color:{state_color_hex(state)};margin-top:4px;">{risk_name}</div>
            <div style="font-size:12px;color:#aaa;margin-top:2px;">Time: {state.time_in_state:.1f}s</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size:11px;color:#888;font-weight:600;text-transform:uppercase;">Avg Safe Driving Time</div>
        <div style="font-size:24px;font-weight:700;color:{'#00c853' if safe_pct >= 70 else '#ff9800' if safe_pct >= 50 else '#f44336'};margin-top:4px;">{safe_pct:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size:11px;color:#888;font-weight:600;text-transform:uppercase;">Detection Window Ratio</div>
        <div style="font-size:20px;font-weight:700;color:#90caf9;margin-top:4px;">{state.detection_ratio*100:.0f}%</div>
        <div style="font-size:12px;color:#aaa;">Frames/1s</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size:11px;color:#888;font-weight:600;text-transform:uppercase;">Frames Processed</div>
        <div style="font-size:20px;font-weight:700;color:#ce93d8;margin-top:4px;">{frame_count:,}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("🚗 Driver Inattention Detection System")
st.caption("Real-time driver monitoring using RT-DETR (Real-Time Detection Transformer) | Fast trigger, slow recovery state machine")

tab_video, tab_webcam = st.tabs(["📁 Upload Video", "📷 Live Webcam"])


# ===========================================================================
# TAB 1: VIDEO UPLOAD
# ===========================================================================

with tab_video:
    uploaded = st.file_uploader(
        "Upload a driving video", type=["mp4", "avi", "mov", "mkv", "webm"],
        help="Supported: MP4, AVI, MOV, MKV, WEBM"
    )

    if uploaded:
        col_vid, col_stats = st.columns([2, 1])

        with col_vid:
            frame_placeholder = st.empty()
        with col_stats:
            st.subheader("📊 Live Stats")
            stats_placeholder = st.empty()

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            start_btn = st.button("▶ Start Analysis", type="primary", key="vid_start")
        with btn_col2:
            stop_btn = st.button("⏹ Stop", key="vid_stop")

        if stop_btn:
            st.session_state.running = False

        if start_btn:
            st.session_state.running = True
            st.session_state.sm = DriverStateMachine()
            st.session_state.profiler = RiskProfiler()
            st.session_state.frame_count = 0

            engine = get_engine()

            # Write uploaded file to temp
            with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as f:
                f.write(uploaded.read())
                tmp_path = f.name

            cap = cv2.VideoCapture(tmp_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 25

            progress = st.progress(0, text="Analyzing video...")

            # ── Shared state between threads ──
            frame_queue = queue.Queue(maxsize=2)  # small buffer, don't let inference run too far ahead
            result_holder = {"frame": None, "state": None, "safe_pct": 0.0, "done": False}
            
            frame_idx = 0
            sm = st.session_state.sm
            alert = st.session_state.alert

            while cap.isOpened() and st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                st.session_state.frame_count += 1

                # Frame skip
                if skip_frames > 0 and (frame_idx % (skip_frames + 1) != 0):
                    continue

                annotated, detected, _ = engine.infer(frame, conf=conf_thresh, iou=iou_thresh)
                state = sm.update(detected)
                st.session_state.profiler.update(state)
                safe_pct = sm.safe_driving_percentage

                # Alert
                # Stop alert immediately when returning to safe
                if state.is_safe:
                    alert.stop()
                elif audio_enabled and alert.is_available:
                    alert.beep(state.risk_level.name, active_class=state.active_class)

                # Render HUD
                annotated = render_frame(annotated, state, safe_pct)
                annotated_rgb = frame_to_rgb(resize_for_display(annotated, max_width=640))
                frame_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

                # Stats panel
                if st.session_state.frame_count % 10 == 0:
                    with stats_placeholder.container():
                        render_stats_panel(state, safe_pct, st.session_state.frame_count)

                # Progress
                if total_frames > 0 and frame_idx % 15 == 0:
                    pct = int((frame_idx / total_frames) * 100)
                    progress.progress(min(pct, 100), text=f"Frame {frame_idx}/{total_frames}")

            cap.release()
            os.unlink(tmp_path)
            if st.session_state.running:
                st.success("✅ Video analysis complete!")
                st.session_state.running = False
            progress.empty()

        if st.session_state.get("profiler") and not st.session_state.running:
            st.divider()
            st.subheader("📄 Session Complete")
            csv_data = st.session_state.profiler.generate_csv(
                st.session_state.sm.safe_driving_percentage
            )
            st.download_button(
                label="📥 Download Driver Risk Profile (CSV)",
                data=csv_data,
                file_name="driver_risk_profile.csv",
                mime="text/csv",
                type="primary",
                key="vid_download",
            )


# ===========================================================================
# TAB 2: WEBCAM
# ===========================================================================

with tab_webcam:
    st.info("💡 **Webcam Mode** — Optimized for low-latency real-time inference. Adjust FPS limit in sidebar to balance speed vs. CPU load.")

    col_cam, col_stats_cam = st.columns([2, 1])

    with col_cam:
        cam_placeholder = st.empty()
    with col_stats_cam:
        st.subheader("📊 Live Stats")
        cam_stats_placeholder = st.empty()

    btn_c1, btn_c2, btn_c3 = st.columns(3)
    with btn_c1:
        cam_start = st.button("▶ Start Webcam", type="primary", key="cam_start")
    with btn_c2:
        cam_stop = st.button("⏹ Stop Webcam", key="cam_stop")
    with btn_c3:
        cam_reset = st.button("🔄 Reset Stats", key="cam_reset")

    if cam_reset:
        st.session_state.sm = DriverStateMachine()
        st.session_state.frame_count = 0

    if cam_stop:
        st.session_state.running = False

    if cam_start:
        st.session_state.running = True
        st.session_state.sm = DriverStateMachine()
        st.session_state.profiler = RiskProfiler()
        st.session_state.frame_count = 0

        engine = get_engine()
        cap = cv2.VideoCapture(0)

        # Webcam performance settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, webcam_fps_limit)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimal buffer for low latency

        if not cap.isOpened():
            st.error("❌ Could not open webcam. Check your camera connection.")
        else:
            sm = st.session_state.sm
            alert = st.session_state.alert
            frame_interval = 1.0 / webcam_fps_limit
            last_frame_time = 0.0

            while st.session_state.running:
                now = time.monotonic()
                elapsed = now - last_frame_time

                # FPS throttle
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                    continue

                ret, frame = cap.read()
                if not ret:
                    st.warning("⚠️ Lost webcam feed.")
                    break

                frame = cv2.flip(frame, 1) # mirror for more natural webcam view

                last_frame_time = time.monotonic()
                st.session_state.frame_count += 1

                annotated, detected, _ = engine.infer(frame, conf=conf_thresh, iou=iou_thresh)
                state = sm.update(detected)
                st.session_state.profiler.update(state)
                safe_pct = sm.safe_driving_percentage
                
                # Alert
                # Stop alert immediately when returning to safe
                if state.is_safe:
                    alert.stop()
                elif audio_enabled and alert.is_available:
                    alert.beep(state.risk_level.name, active_class=state.active_class)

                annotated = render_frame(annotated, state, safe_pct)
                annotated_rgb = frame_to_rgb(annotated)
                cam_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

                with cam_stats_placeholder.container():
                    render_stats_panel(state, safe_pct, st.session_state.frame_count)

            cap.release()

    if st.session_state.get("profiler") and not st.session_state.running:
        st.divider()
        st.subheader("📄 Session Complete")
        csv_data = st.session_state.profiler.generate_csv(
            st.session_state.sm.safe_driving_percentage
        )
        st.download_button(
            label="📥 Download Driver Risk Profile (CSV)",
            data=csv_data,
            file_name="driver_risk_profile.csv",
            mime="text/csv",
            type="primary",
            key="cam_download",
        )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption("⚠️ The current model was trained exclusively on front-facing driver view images. It may not perform well on side or rear views, or in non-driving contexts. For best results, use clear front-facing footage with good lighting. Always validate model performance on your specific use case and data!")