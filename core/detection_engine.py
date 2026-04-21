"""
Detection Engine
Wraps YOLO11n inference with frame skipping and preprocessing optimization.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import threading
from core.state_machine import CLASS_CONFIG


CLASSES = [
    "cigarette",
    "closed_eyes",
    "drink_or_food",
    "hand_near_head",
    "inattentive_gaze",
    "open_mouth",
    "phone",
]


class DetectionEngine:
    """
    Thin wrapper around YOLO11n for driver inattention detection.
    Thread-safe for webcam use.
    """

    def __init__(self, model_path: str = "best_rtdetr.pt"):
        self.model = YOLO(model_path)
        #if model_path.endswith("yolo11n.pt"):
        #    self.model.fuse()  # fuse Conv+BN layers for faster inference
        self._lock = threading.Lock()

    def infer(
        self,
        frame: np.ndarray,
        conf: float = 0.4,
        iou: float = 0.4,
        imgsz: int = 640,
    ) -> tuple[np.ndarray, set, list]:
        """
        Run inference on a single BGR frame.

        Returns:
            annotated_frame: frame with bounding boxes drawn
            detected_classes: set of class names detected
            detections: list of dicts with box/conf/class info
        """
        with self._lock:
            results = self.model.predict(
                frame,
                conf=conf,
                iou=iou,
                imgsz=640,
                verbose=False,
                stream=False,
                device=0,
            )

        result = results[0]
        detected_classes = set()
        detections = []

        if result.boxes is not None and len(result.boxes):
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names.get(cls_id, str(cls_id))
                confidence = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy().astype(int)

                detected_classes.add(cls_name)
                detections.append({
                    "class": cls_name,
                    "conf": confidence,
                    "xyxy": xyxy,
                })

        annotated = self._draw_boxes(frame, detections)
        return annotated, detected_classes, detections

    def _draw_boxes(self, frame: np.ndarray, detections: list) -> np.ndarray:
        for det in detections:
            cls = det["class"]
            conf = det["conf"]
            x1, y1, x2, y2 = det["xyxy"]
            cfg = CLASS_CONFIG.get(cls, {})
            color = cfg.get("color", (0, 255, 0))
            # BGR for cv2
            color_bgr = (color[2], color[1], color[0]) if len(color) == 3 else color

            cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)

            label = f"{cls} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color_bgr, -1)
            cv2.putText(
                frame, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
            )
        return frame
