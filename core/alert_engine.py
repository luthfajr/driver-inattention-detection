"""
Alert Engine v2 — Voice-based, class-specific alerts using pygame.
"""

import threading
import time
import os
import pygame
from typing import Optional

ALERT_COOLDOWN = {      # seconds to wait after clip before next alert
    "CRITICAL": 1.5,   
    "HIGH":     3.0,
    "MEDIUM":   5.0,
    "LOW":      8.0,
}

class AlertEngine:
    def __init__(self, alerts_dir: str = "alerts"):
        self.alerts_dir = alerts_dir
        self._available = False
        self._lock = threading.Lock()
        self._beep_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_class = None          # ← make sure this line exists
        self._last_beep_time = 0.0
        self._try_init()

    def _try_init(self):
        try:
            pygame.mixer.init()
            self._available = True
        except Exception:
            self._available = False

    def beep(self, risk_level_name: str = "MEDIUM", active_class: Optional[str] = None):
        """Fire a non-blocking voice alert for the active class."""
        if not self._available:
            return
        
        # If state changed to safe OR different class → stop current clip immediately
        if active_class != self._last_class:
            self.stop()

        self._last_class = active_class

        with self._lock:
            if self._beep_thread and self._beep_thread.is_alive():
                return  # still playing, don't overlap
            
        self._stop_event.clear()   # reset stop flag before new clip
        thread = threading.Thread(
            target=self._play_clip,
            args=(active_class, risk_level_name),
            daemon=True,
        )
        with self._lock:
            self._beep_thread = thread
        thread.start()

    def stop(self):
        """Immediately stop any playing clip."""
        self._stop_event.set()
        try:
            pygame.mixer.stop()   # cuts audio instantly
        except Exception:
            pass

    def _play_clip(self, active_class: Optional[str], risk_level_name: str = "MEDIUM"):
        try:
            if active_class is None:
                return
            path = os.path.join(self.alerts_dir, f"{active_class}.mp3")
            if not os.path.exists(path):
                return  # Silently skip if file missing
            
            sound = pygame.mixer.Sound(path)
            sound.play()

            duration = sound.get_length()
            # Wait for clip + cooldown before allowing next beep
            cooldown = ALERT_COOLDOWN.get(risk_level_name, 6.0)
            total_wait = duration + cooldown
            elapsed = 0.0
            interval = 0.05   # check stop every 50ms

            while elapsed < total_wait:
                if self._stop_event.is_set():
                    pygame.mixer.stop()
                    return   # exit immediately
                time.sleep(interval)
                elapsed += interval

        except Exception:
            pass

    @property
    def is_available(self) -> bool:
        return self._available