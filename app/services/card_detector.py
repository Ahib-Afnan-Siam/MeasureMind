import os
from typing import Optional, List
import numpy as np
from ultralytics import YOLO


class CardDetector:
    """Detects a reference credit card using a dedicated YOLO model (card.pt).

    Returns the highest-confidence card bounding box, or None if no card is
    found. The pipeline can then fall back to a user-marked box.
    """

    def __init__(self, model_path: str = "models/card/card.pt"):
        self.available = os.path.exists(model_path)
        self.model = YOLO(model_path) if self.available else None

    def detect(self, image: np.ndarray, conf: float = 0.25) -> Optional[List[float]]:
        """Return [x1, y1, x2, y2] (pixels) of the best card, or None."""
        if not self.available or self.model is None:
            return None

        results = self.model.predict(image, conf=conf, verbose=False)
        best_box = None
        best_conf = -1.0

        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                c = float(box.conf[0])
                if c > best_conf:
                    best_conf = c
                    xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                    best_box = [float(v) for v in xyxy]

        return best_box