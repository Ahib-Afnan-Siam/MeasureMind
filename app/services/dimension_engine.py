import cv2
import numpy as np
from typing import Dict, Any, Optional, List

MIN_CONFIDENCE = 0.75


class DimensionEngine:
    def __init__(self):
        pass

    def calculate(
        self,
        contour: List[List[float]] | np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        view_type: Optional[str] = None,
        mm_per_pixel: Optional[float] = None
    ) -> Dict[str, Any]:
        # Initialize outputs
        result = {
            "length_mm": None,
            "width_mm": None,
            "height_mm": None,
            "length_confidence": 0.0,
            "width_confidence": 0.0,
            "height_confidence": 0.0,
            "status": "measurement_failed"
        }

        if contour is None or len(contour) == 0 or mm_per_pixel is None:
            return result

        # Convert contour to numpy array
        contour_np = np.array(contour, dtype=np.int32)

        # Get min area rect for object footprint
        rect = cv2.minAreaRect(contour_np)
        (center), (width_px, height_px), angle = rect
        max_px = max(width_px, height_px)
        min_px = min(width_px, height_px)

        # Calculate per dimension confidences and values based on view
        if view_type == "top":
            length_mm = max_px * mm_per_pixel
            width_mm = min_px * mm_per_pixel

            result["length_mm"] = length_mm
            result["width_mm"] = width_mm
            result["height_mm"] = None

            result["length_confidence"] = 0.95
            result["width_confidence"] = 0.92
            result["height_confidence"] = 0.0

            if length_mm and width_mm:
                result["status"] = "partial_measurement"

        elif view_type == "front":
            length_mm = max_px * mm_per_pixel
            height_mm = min_px * mm_per_pixel

            result["length_mm"] = length_mm
            result["width_mm"] = None
            result["height_mm"] = height_mm

            result["length_confidence"] = 0.95
            result["width_confidence"] = 0.0
            result["height_confidence"] = 0.92

            if length_mm and height_mm:
                result["status"] = "partial_measurement"

        elif view_type == "side":
            width_mm = max_px * mm_per_pixel
            height_mm = min_px * mm_per_pixel

            result["length_mm"] = None
            result["width_mm"] = width_mm
            result["height_mm"] = height_mm

            result["length_confidence"] = 0.0
            result["width_confidence"] = 0.95
            result["height_confidence"] = 0.92

            if width_mm and height_mm:
                result["status"] = "partial_measurement"

        elif view_type == "perspective":
            length_mm = max_px * mm_per_pixel
            width_mm = min_px * mm_per_pixel

            result["length_mm"] = length_mm
            result["width_mm"] = width_mm
            result["length_confidence"] = 0.85
            result["width_confidence"] = 0.82

            # Use depth map to estimate height confidence
            if depth_map is not None and len(depth_map.shape) == 2:
                # Create a mask for the contour
                mask = np.zeros(depth_map.shape, dtype=np.uint8)
                cv2.drawContours(mask, [contour_np], -1, 255, -1)
                object_depth = depth_map[mask > 0]

                if len(object_depth) > 0:
                    depth_range = np.max(object_depth) - np.min(object_depth)
                    depth_std = np.std(object_depth)

                    # Higher depth range = better visibility for 3D
                    height_confidence = min(0.85, (depth_range / 1000.0) + 0.5)
                    result["height_confidence"] = height_confidence

                    if height_confidence >= MIN_CONFIDENCE:
                        # For perspective view, we could estimate height here
                        # For MVP, we'll leave it as None but track confidence
                        result["height_mm"] = None

            if length_mm and width_mm:
                result["status"] = "partial_measurement"
                if result["height_mm"] is not None:
                    result["status"] = "complete"

        # Apply confidence thresholding
        if result["length_confidence"] < MIN_CONFIDENCE:
            result["length_mm"] = None
        if result["width_confidence"] < MIN_CONFIDENCE:
            result["width_mm"] = None
        if result["height_confidence"] < MIN_CONFIDENCE:
            result["height_mm"] = None

        # Final status check
        if result["length_mm"] is None and result["width_mm"] is None and result["height_mm"] is None:
            result["status"] = "measurement_failed"
        elif result["length_mm"] is not None and result["width_mm"] is not None and result["height_mm"] is not None:
            result["status"] = "complete"
        else:
            result["status"] = "partial_measurement"

        return result
