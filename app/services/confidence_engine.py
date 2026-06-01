import numpy as np
from typing import Dict, Any, Optional


class ConfidenceEngine:
    def __init__(self):
        pass

    def calculate(
        self,
        detection_confidence: float,
        segmentation_confidence: float,
        scale_confidence: float,
        view_confidence: float,
        view_type: Optional[str] = None,
        depth_range: Optional[float] = None
    ) -> Dict[str, Any]:
        # Weighted scoring as suggested by user
        base_confidence = (
            detection_confidence * 0.30 +
            segmentation_confidence * 0.25 +
            scale_confidence * 0.25 +
            view_confidence * 0.20
        )

        # Per dimension confidence based on view type
        length_confidence = base_confidence
        width_confidence = base_confidence
        height_confidence = base_confidence

        if view_type == "top":
            height_confidence = base_confidence * 0.20
        elif view_type == "front":
            width_confidence = base_confidence * 0.20
        elif view_type == "side":
            length_confidence = base_confidence * 0.20
        elif view_type == "perspective":
            # Apply depth confidence to height for perspective view
            if depth_range is not None:
                depth_confidence = min(depth_range / 1000, 1.0)
                height_confidence *= depth_confidence

        # Ensure all confidences are between 0 and 1
        length_confidence = max(0.0, min(1.0, length_confidence))
        width_confidence = max(0.0, min(1.0, width_confidence))
        height_confidence = max(0.0, min(1.0, height_confidence))

        # Calculate overall confidence (average of non-None dimensions)
        confidences = []
        if view_type in ["top", "perspective"]:
            confidences.append(length_confidence)
            confidences.append(width_confidence)
        if view_type in ["front", "perspective"]:
            confidences.append(length_confidence)
            confidences.append(height_confidence)
        if view_type in ["side", "perspective"]:
            confidences.append(width_confidence)
            confidences.append(height_confidence)
        if len(confidences) == 0:
            confidences = [length_confidence, width_confidence, height_confidence]

        overall_confidence = np.mean(confidences)
        overall_confidence = max(0.0, min(1.0, overall_confidence))

        # Calculate confidence grade
        confidence_grade = "F"
        if overall_confidence >= 0.90:
            confidence_grade = "A"
        elif overall_confidence >= 0.80:
            confidence_grade = "B"
        elif overall_confidence >= 0.70:
            confidence_grade = "C"
        elif overall_confidence >= 0.50:
            confidence_grade = "D"

        return {
            "detection_confidence": detection_confidence,
            "segmentation_confidence": segmentation_confidence,
            "scale_confidence": scale_confidence,
            "view_confidence": view_confidence,
            "base_confidence": base_confidence,
            "length_confidence": length_confidence,
            "width_confidence": width_confidence,
            "height_confidence": height_confidence,
            "overall_confidence": overall_confidence,
            "confidence_grade": confidence_grade
        }
