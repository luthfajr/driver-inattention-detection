"""
Driver Inattention State Machine
Production-grade sliding window state machine with fast trigger / slow recovery.
"""

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Constants & tunables
# ---------------------------------------------------------------------------

WINDOW_SECONDS = 1.0          # Sliding window duration
FPS_ESTIMATE = 15             # Conservative FPS for window sizing
WINDOW_MAXLEN = int(WINDOW_SECONDS * FPS_ESTIMATE * 2)  # headroom

# Thresholds (fraction of frames in window that must contain detection)
DANGER_TRIGGER_RATIO = 0.60   # 60% frames → trigger danger (FAST trigger)
SAFE_RECOVERY_RATIO = 0.15    # <15% frames with detections → recover to safe (SLOW recovery)

# Time gates: detection must persist for this many seconds before state changes
DANGER_TIME_GATE = 1.0        # seconds of sustained detection before state → DANGER
SAFE_TIME_GATE = 2.0          # seconds of sustained clear before state → SAFE

# Risk levels
class RiskLevel(Enum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


# ---------------------------------------------------------------------------
# Per-class risk config
# ---------------------------------------------------------------------------

CLASS_CONFIG = {
    "cigarette": {
        "state_label": "Distracted (Smoking)",
        "risk": RiskLevel.MEDIUM,
        "color": (255, 140, 0),      # vivid orange
    },
    "closed_eyes": {
        "state_label": "Drowsy / Eyes Closed",
        "risk": RiskLevel.CRITICAL,
        "color": (220, 30, 30),      # strong red
    },
    "drink_or_food": {
        "state_label": "Distracted (Eating/Drinking)",
        "risk": RiskLevel.LOW,
        "color": (0, 200, 180),      # teal / cyan
    },
    "hand_near_head": {
        "state_label": "Distracted (Hand Near Head)",
        "risk": RiskLevel.MEDIUM,
        "color": (180, 0, 220),      # purple
    },
    "inattentive_gaze": {
        "state_label": "Inattentive Gaze",
        "risk": RiskLevel.HIGH,
        "color": (255, 210, 0),      # bold yellow
    },
    "open_mouth": {
        "state_label": "Distracted (Yawning)",
        "risk": RiskLevel.LOW,
        "color": (0, 200, 80),       # green
    },
    "phone": {
        "state_label": "Distracted (Phone Use)",
        "risk": RiskLevel.CRITICAL,
        "color": (220, 50, 50),      # crimson red (distinct from closed_eyes by shade)
    },
}

RISK_PRIORITY = [
    RiskLevel.CRITICAL,
    RiskLevel.HIGH,
    RiskLevel.MEDIUM,
    RiskLevel.LOW,
    RiskLevel.NONE,
]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FrameRecord:
    timestamp: float
    detected_classes: set  # set of class names detected in this frame


@dataclass
class DriverState:
    is_safe: bool = True
    active_class: Optional[str] = None
    state_label: str = "Safe Driving"
    risk_level: RiskLevel = RiskLevel.NONE
    color: tuple = (0, 200, 0)
    detection_ratio: float = 0.0
    time_in_state: float = 0.0


# ---------------------------------------------------------------------------
# Sliding Window
# ---------------------------------------------------------------------------

class SlidingWindow:
    """Fixed-time sliding window of frame records."""

    def __init__(self, window_seconds: float = WINDOW_SECONDS):
        self.window_seconds = window_seconds
        self._records: deque = deque()

    def push(self, record: FrameRecord):
        self._records.append(record)
        self._evict()

    def _evict(self):
        now = time.monotonic()
        cutoff = now - self.window_seconds
        while self._records and self._records[0].timestamp < cutoff:
            self._records.popleft()

    def detection_ratio(self, class_name: Optional[str] = None) -> float:
        """Fraction of frames in window that detected given class (or any class if None)."""
        if not self._records:
            return 0.0
        if class_name is None:
            count = sum(1 for r in self._records if r.detected_classes)
        else:
            count = sum(1 for r in self._records if class_name in r.detected_classes)
        return count / len(self._records)

    def dominant_class(self) -> Optional[str]:
        """Return the highest-risk class that appears in enough frames."""
        class_counts: dict = {}
        total = len(self._records)
        if total == 0:
            return None
        for r in self._records:
            for c in r.detected_classes:
                class_counts[c] = class_counts.get(c, 0) + 1

        # Sort by risk level descending, then by count
        candidates = [
            (cls, cnt / total)
            for cls, cnt in class_counts.items()
            if cnt / total >= DANGER_TRIGGER_RATIO
        ]
        if not candidates:
            return None

        # Pick highest risk
        def risk_sort_key(item):
            cls, ratio = item
            cfg = CLASS_CONFIG.get(cls, {})
            risk = cfg.get("risk", RiskLevel.NONE)
            return (RISK_PRIORITY.index(risk), -ratio)

        candidates.sort(key=risk_sort_key)
        return candidates[0][0] if candidates else None

    def __len__(self):
        return len(self._records)


# ---------------------------------------------------------------------------
# Main State Machine
# ---------------------------------------------------------------------------

class DriverStateMachine:
    """
    Driver inattention state machine.

    Design principles:
    - Fast danger trigger (DANGER_TIME_GATE seconds of sustained detection)
    - Slow safe recovery (SAFE_TIME_GATE seconds of sustained clear)
    - Sliding window smoothing to prevent single-frame flicker
    - Tracks safe driving time percentage
    """

    def __init__(self):
        self.window = SlidingWindow(WINDOW_SECONDS)
        self._current_state = DriverState()

        # State transition tracking
        self._state_start_time = time.monotonic()
        self._candidate_state_start: Optional[float] = None
        self._candidate_is_danger: Optional[bool] = None

        # Safe driving time tracking
        self._session_start = time.monotonic()
        self._total_safe_seconds = 0.0
        self._last_tick = time.monotonic()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, detected_classes: set) -> DriverState:
        """
        Feed a new frame's detections. Returns updated DriverState.
        """
        now = time.monotonic()
        dt = now - self._last_tick
        self._last_tick = now

        # Track safe time
        if self._current_state.is_safe:
            self._total_safe_seconds += dt

        # Push frame into window
        record = FrameRecord(timestamp=now, detected_classes=detected_classes)
        self.window.push(record)

        # Compute window stats
        overall_ratio = self.window.detection_ratio()
        dominant = self.window.dominant_class()

        # Determine what the window "wants" the state to be
        want_danger = dominant is not None  # dominant already filtered by ratio threshold

        # Time-gate logic for smooth transitions
        if want_danger:
            if self._candidate_is_danger is not True:
                # Start timing the danger candidate
                self._candidate_is_danger = True
                self._candidate_state_start = now

            elapsed = now - (self._candidate_state_start or now)
            if elapsed >= DANGER_TIME_GATE:
                # Confirmed danger
                self._set_danger_state(dominant, overall_ratio, now)
            # else: still in time gate, hold current state
        else:
            if self._candidate_is_danger is not False:
                self._candidate_is_danger = False
                self._candidate_state_start = now

            elapsed = now - (self._candidate_state_start or now)
            if elapsed >= SAFE_TIME_GATE:
                # Confirmed safe
                self._set_safe_state(overall_ratio, now)
            # else: still in time gate, hold current state

        self._current_state.time_in_state = now - self._state_start_time
        self._current_state.detection_ratio = overall_ratio
        return self._current_state

    @property
    def safe_driving_percentage(self) -> float:
        """Percentage of session time in safe state (0–100)."""
        elapsed = time.monotonic() - self._session_start
        if elapsed < 0.1:
            return 100.0
        return min(100.0, (self._total_safe_seconds / elapsed) * 100)

    def reset(self):
        self.__init__()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _set_danger_state(self, dominant_class: str, ratio: float, now: float):
        cfg = CLASS_CONFIG.get(dominant_class, {})
        new_label = cfg.get("state_label", "Dangerous Driving")
        new_risk = cfg.get("risk", RiskLevel.HIGH)
        new_color = cfg.get("color", (0, 0, 255))

        # Only reset state timer if transitioning from safe or different class
        if self._current_state.is_safe or self._current_state.active_class != dominant_class:
            self._state_start_time = now

        self._current_state = DriverState(
            is_safe=False,
            active_class=dominant_class,
            state_label=new_label,
            risk_level=new_risk,
            color=new_color,
            detection_ratio=ratio,
            time_in_state=now - self._state_start_time,
        )

    def _set_safe_state(self, ratio: float, now: float):
        if not self._current_state.is_safe:
            self._state_start_time = now

        self._current_state = DriverState(
            is_safe=True,
            active_class=None,
            state_label="Safe Driving",
            risk_level=RiskLevel.NONE,
            color=(0, 200, 0),
            detection_ratio=ratio,
            time_in_state=now - self._state_start_time,
        )
