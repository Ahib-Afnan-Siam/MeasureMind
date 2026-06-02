import cv2
import numpy as np
from typing import Dict, Any, List, Optional


REFERENCE_OBJECTS = {
    "credit_card": {
        "width_mm": 85.60,
        "height_mm": 53.98
    },
    "a4": {
        "width_mm": 210,
        "height_mm": 297
    },
    "iphone_14": {
        "width_mm": 71.5,
        "height_mm": 146.7
    },
    "usd_bill": {
        "width_mm": 156,
        "height_mm": 66.3
    }
}


class ReferenceScaling:
    def __init__(self):
        pass
    
    def compute_scale(
        self,
        reference_name: str,
        reference_contour: np.ndarray,
        manual_mm_per_pixel: Optional[float] = None
    ) -> Dict[str, Any]:
        if manual_mm_per_pixel is not None:
            return {
                "reference_name": "manual",
                "pixel_width": 0.0,
                "pixel_height": 0.0,
                "real_width_mm": 0.0,
                "real_height_mm": 0.0,
                "mm_per_pixel_x": manual_mm_per_pixel,
                "mm_per_pixel_y": manual_mm_per_pixel,
                "mm_per_pixel": manual_mm_per_pixel,
                "scale_confidence": 1.0
            }
        
        if reference_name not in REFERENCE_OBJECTS:
            raise ValueError(f"Unknown reference object: {reference_name}")
        
        reference_spec = REFERENCE_OBJECTS[reference_name]
        
        # Use cv2.minAreaRect to get width/height in pixels even if rotated
        rect = cv2.minAreaRect(reference_contour)
        (center_x, center_y), (width_px, height_px), angle = rect
        
        # Order to match reference spec (width/height order doesn't matter as we use both axes)
        real_width_mm = reference_spec["width_mm"]
        real_height_mm = reference_spec["height_mm"]
        
        mm_per_pixel_x = real_width_mm / width_px if width_px > 0 else 0.0
        mm_per_pixel_y = real_height_mm / height_px if height_px > 0 else 0.0
        
        # Calculate average mm per pixel
        mm_per_pixel = (mm_per_pixel_x + mm_per_pixel_y) / 2
        
        # Calculate scale confidence based on difference between x and y scales
        scale_error = abs(mm_per_pixel_x - mm_per_pixel_y) / mm_per_pixel if mm_per_pixel > 0 else 1.0
        scale_confidence = max(0.0, min(1.0, 1.0 - scale_error))
        
        return {
            "reference_name": reference_name,
            "pixel_width": width_px,
            "pixel_height": height_px,
            "real_width_mm": real_width_mm,
            "real_height_mm": real_height_mm,
            "mm_per_pixel_x": mm_per_pixel_x,
            "mm_per_pixel_y": mm_per_pixel_y,
            "mm_per_pixel": mm_per_pixel,
            "scale_confidence": scale_confidence
        }


def mm_per_pixel_from_bbox(reference_name: str, bbox) -> float:
    """Compute mm-per-pixel from a user-marked reference bounding box.

    bbox: [x1, y1, x2, y2] in ORIGINAL image pixel coordinates.
    Orientation-independent: the longer pixel side is matched to the longer
    real-world side, so it works whether the card is portrait or landscape.
    """
    if reference_name not in REFERENCE_OBJECTS:
        raise ValueError(f"Unknown reference object: {reference_name}")

    spec = REFERENCE_OBJECTS[reference_name]
    x1, y1, x2, y2 = bbox
    w_px = abs(x2 - x1)
    h_px = abs(y2 - y1)
    if w_px <= 0 or h_px <= 0:
        raise ValueError("Invalid reference bbox (zero size)")

    long_px = max(w_px, h_px)
    short_px = min(w_px, h_px)
    long_mm = max(spec["width_mm"], spec["height_mm"])
    short_mm = min(spec["width_mm"], spec["height_mm"])

    return ((long_mm / long_px) + (short_mm / short_px)) / 2.0