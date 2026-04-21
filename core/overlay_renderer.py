"""
Overlay Renderer
Draws HUD elements on frames: state banner, safe driving %, risk indicator.
"""

import cv2
import numpy as np
from core.state_machine import DriverState, RiskLevel


RISK_LABELS = {
    RiskLevel.NONE: "SAFE",
    RiskLevel.LOW: "LOW RISK",
    RiskLevel.MEDIUM: "MEDIUM RISK",
    RiskLevel.HIGH: "HIGH RISK",
    RiskLevel.CRITICAL: "CRITICAL!",
}

RISK_COLORS = {
    RiskLevel.NONE: (0, 200, 0),
    RiskLevel.LOW: (255, 180, 0),    # amber/yellow
    RiskLevel.MEDIUM: (255, 120, 0),    # orange
    RiskLevel.HIGH: (220, 50, 0),     # red-orange
    RiskLevel.CRITICAL: (200, 0, 0),      # deep red
}

SCALE = 0.75

def _alpha_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple, alpha: float):
    """Draw a semi-transparent filled rectangle."""
    # Cast all coords to int — SCALE multiplication can produce floats
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_state_banner(frame: np.ndarray, state: DriverState) -> np.ndarray:
    """Top banner showing current driver state."""
    h, w = frame.shape[:2]
    banner_h = int(52 * SCALE)

    # Background
    bgr = (state.color[2], state.color[1], state.color[0])
    _alpha_rect(frame, 0, 0, w, banner_h, bgr, 0.75)

    # State label
    label = state.state_label.upper()
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.85 * SCALE
    thickness = max(1, int(2 * SCALE))
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    tx = (w - tw) // 2
    ty = (banner_h + th) // 2 - 2
    cv2.putText(frame, label, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Time in state (right side)
    time_str = f"{state.time_in_state:.1f}s"
    cv2.putText(frame, time_str, (w - int(70 * SCALE), ty), font, 0.55 * SCALE, (220, 220, 220), 1, cv2.LINE_AA)

    return frame


def draw_safe_driving_stat(frame: np.ndarray, safe_pct: float) -> np.ndarray:
    """Bottom-left: Average Safe Driving Time %."""
    h, w = frame.shape[:2]
    label = f"Avg Safe Driving Time: {safe_pct:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58 * SCALE
    thickness = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    pad = int(8 * SCALE)
    x, y = 10, h - int(14 * SCALE)

    _alpha_rect(frame, x - pad, y - th - pad, x + tw + pad, y + pad, (30, 30, 30), 0.6)
    # Color the % based on value
    if safe_pct >= 90:
        color = (0, 220, 0)
    elif safe_pct >= 70:
        color = (0, 200, 220)
    elif safe_pct >= 50:
        color = (0, 140, 255)
    else:
        color = (0, 60, 220)

    cv2.putText(frame, label, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return frame


def draw_risk_indicator(frame: np.ndarray, state: DriverState) -> np.ndarray:
    """Top-right corner: risk level pill."""
    h, w = frame.shape[:2]
    risk_text = RISK_LABELS.get(state.risk_level, "UNKNOWN")
    risk_color = RISK_COLORS.get(state.risk_level, (128, 128, 128))
    bgr = (risk_color[2], risk_color[1], risk_color[0])

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55 * SCALE
    (tw, th), _ = cv2.getTextSize(risk_text, font, scale, 1)
    pad = 6 * SCALE
    x = w - tw - pad * 2 - 4
    y = 60
    _alpha_rect(frame, x - pad, y, x + tw + pad, y + th + pad * 2, bgr, 0.8)
    cv2.putText(frame, risk_text, (int(x), int(y + th + pad - 2)), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_detection_ratio_bar(frame: np.ndarray, ratio: float, state: DriverState) -> np.ndarray:
    """Small horizontal bar bottom-right showing detection ratio in window."""
    h, w = frame.shape[:2]
    bar_w = int(150 * SCALE)
    bar_h = int(12 * SCALE)
    x = w - bar_w - 10
    y = h - int(30 * SCALE)

    # Background
    _alpha_rect(frame, x - 2, y - 2, x + bar_w + 2, y + bar_h + 2, (30, 30, 30), 0.6)
    # Fill
    fill_w = int(bar_w * min(ratio, 1.0))
    if fill_w > 0:
        bgr = (state.color[2], state.color[1], state.color[0])
        cv2.rectangle(frame, (int(x), int(y)), (int(x + fill_w), int(y + bar_h)), bgr, -1)

    label = f"Detection: {ratio*100:.0f}%"
    cv2.putText(frame, label, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def render_frame(frame: np.ndarray, state: DriverState, safe_pct: float) -> np.ndarray:
    """Apply all HUD overlays to a frame."""
    frame = draw_state_banner(frame, state)
    frame = draw_safe_driving_stat(frame, safe_pct)
    frame = draw_risk_indicator(frame, state)
    frame = draw_detection_ratio_bar(frame, state.detection_ratio, state)
    return frame
