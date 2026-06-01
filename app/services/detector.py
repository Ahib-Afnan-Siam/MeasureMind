import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Any


class ObjectDetector:
    def __init__(self, model_path: str = "models/best/best.pt"):
        self.model = YOLO(model_path)
        self.class_mapping = {
            "carton model - v3 2023-07-27 8-53am": "carton"
        }
    
    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        results = self.model(image)
        detections = []
        for result in results:
            for box in result.boxes:
                raw_class_name = self.model.names[int(box.cls[0])]
                class_name = self.class_mapping.get(raw_class_name, raw_class_name)
                detections.append({
                    "class_id": int(box.cls[0]),
                    "class_name": class_name,
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist()
                })
        return detections
