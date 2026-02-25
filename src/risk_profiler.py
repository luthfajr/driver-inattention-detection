"""
Risk Profiler
Logs session events and generates a downloadable Driver Risk Profile CSV.
"""

import time
import csv
import io
from dataclasses import dataclass
from typing import Optional
from src.state_machine import DriverState, CLASS_CONFIG


@dataclass
class SessionEvent:
    timestamp: float
    event_type: str        # "DANGER_START", "DANGER_END", "SESSION_END"
    active_class: str
    state_label: str
    duration_seconds: float = 0.0


class RiskProfiler:
    def __init__(self):
        self._session_start = time.monotonic()
        self._events: list[SessionEvent] = []
        self._danger_start: Optional[float] = None
        self._current_danger_class: Optional[str] = None
        self._last_state_was_safe: bool = True
        self._class_durations: dict = {cls: 0.0 for cls in CLASS_CONFIG}
        self._transition_count: int = 0
        self._total_frames: int = 0
        self._danger_frames: int = 0

    def update(self, state: DriverState):
        """Call every frame with the current driver state."""
        self._total_frames += 1
        now = time.monotonic()

        if not state.is_safe:
            self._danger_frames += 1

        # Detect safe → danger transition
        if self._last_state_was_safe and not state.is_safe:
            self._danger_start = now
            self._current_danger_class = state.active_class
            self._transition_count += 1
            self._events.append(SessionEvent(
                timestamp=now - self._session_start,
                event_type="DANGER_START",
                active_class=state.active_class or "unknown",
                state_label=state.state_label,
            ))

        # Detect danger → different class (mid-danger class switch)
        elif (not self._last_state_was_safe and not state.is_safe and
            state.active_class != self._current_danger_class):

            # Close out the previous class
            if self._danger_start:
                dur = now - self._danger_start
                if self._current_danger_class in self._class_durations:
                    self._class_durations[self._current_danger_class] += dur

                # Log end of previous class
                self._events.append(SessionEvent(
                    timestamp=now - self._session_start,
                    event_type="CLASS_SWITCH",
                    active_class=self._current_danger_class or "unknown",
                    state_label=f"Switched away from {self._current_danger_class}",
                    duration_seconds=round(dur, 2),
                ))

            # Start new class
            self._danger_start = now
            self._current_danger_class = state.active_class
            self._transition_count += 1
            self._events.append(SessionEvent(
                timestamp=now - self._session_start,
                event_type="DANGER_START",
                active_class=state.active_class or "unknown",
                state_label=state.state_label,
            ))

        # Detect danger → safe transition
        elif not self._last_state_was_safe and state.is_safe:
            if self._danger_start:
                dur = now - self._danger_start
                if self._current_danger_class in self._class_durations:
                    self._class_durations[self._current_danger_class] += dur

                self._events.append(SessionEvent(
                    timestamp=now - self._session_start,
                    event_type="DANGER_END",
                    active_class=self._current_danger_class or "unknown",
                    state_label="Safe Driving",
                    duration_seconds=round(dur, 2),
                ))
                self._danger_start = None
                self._current_danger_class = None

        self._last_state_was_safe = state.is_safe

    def generate_csv(self, safe_driving_pct: float) -> str:
        """
        Generate full Driver Risk Profile as a CSV string.
        Returns string — Streamlit can offer it as download directly.
        """
        now = time.monotonic()
        session_duration = now - self._session_start

        # Flush unclosed danger state
        if self._danger_start is not None and self._current_danger_class is not None:
            dur = now - self._danger_start
            if self._current_danger_class in self._class_durations:
                self._class_durations[self._current_danger_class] += dur
            self._events.append(SessionEvent(
                timestamp=now - self._session_start,
                event_type="SESSION_END_DANGER",
                active_class=self._current_danger_class,
                state_label=f"Session ended during danger state",
                duration_seconds=round(dur, 2),
            ))
            self._danger_start = None   # prevent double-counting if called again

        output = io.StringIO()
        writer = csv.writer(output)

        # ── Section 1: Session Summary ──
        writer.writerow(["DRIVER RISK PROFILE"])
        writer.writerow([])
        writer.writerow(["SESSION SUMMARY"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Session Duration (s)", round(session_duration, 1)])
        writer.writerow(["Total Frames Processed", self._total_frames])
        writer.writerow(["Safe Driving Time (%)", round(safe_driving_pct, 1)])
        writer.writerow(["Danger Frames (%)", round((self._danger_frames / max(self._total_frames, 1)) * 100, 1)])
        writer.writerow(["Total Safe to Danger Transitions", self._transition_count])
        writer.writerow([])

        # ── Section 2: Time per Behavior ──
        writer.writerow(["TIME SPENT IN EACH DANGER BEHAVIOR"])
        writer.writerow(["Behavior Class", "Total Duration (s)", "% of Session", "Risk Level"])
        for cls, dur in sorted(self._class_durations.items(), key=lambda x: -x[1]):
            pct = round((dur / max(session_duration, 1)) * 100, 1)
            risk = CLASS_CONFIG[cls]["risk"].name
            writer.writerow([cls, round(dur, 1), pct, risk])
        writer.writerow([])

        # ── Section 3: Event Log ──
        writer.writerow(["FULL EVENT LOG"])
        writer.writerow(["Time (s)", "Event", "Behavior Class", "State Label", "Duration (s)"])
        for ev in self._events:
            writer.writerow([
                round(ev.timestamp, 1),
                ev.event_type,
                ev.active_class,
                ev.state_label,
                ev.duration_seconds if ev.duration_seconds > 0 else "",
            ])

        return output.getvalue()