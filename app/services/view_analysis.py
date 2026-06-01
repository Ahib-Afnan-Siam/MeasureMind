import cv2
import numpy as np
from typing import Dict, Any, List, Optional


class ViewAnalyzer:
    def __init__(self):
        pass
    
    def analyze(
        self, 
        image: np.ndarray,
        polygon: Optional[List[List[float]]] = None,
        mask: Optional[List[List[int]]] = None,
        depth_map: Optional[np.ndarray] = None,
        bbox: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        issues = []
        recommendations = []
        is_valid = True
        
        # Original quality checks
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        if laplacian_var < 100:
            issues.append("Image appears blurry")
            recommendations.append("Use a clearer image or steady camera")
            is_valid = False
        
        mean_brightness = np.mean(gray)
        if mean_brightness < 50:
            issues.append("Image is too dark")
            recommendations.append("Increase lighting")
            is_valid = False
        elif mean_brightness > 200:
            issues.append("Image is too bright")
            recommendations.append("Decrease lighting")
            is_valid = False
        
        # View analysis fields
        view_type = None
        confidence = 0.0
        aspect_ratio = None
        depth_std = None
        depth_range = None
        polygon_corners = None
        
        # Only proceed if we have required inputs
        if polygon and mask and depth_map is not None and bbox:
            polygon_corners = len(polygon)
            
            # Step 1: Extract geometry from contour/polygon
            poly_np = np.array(polygon, dtype=np.int32)
            rect = cv2.minAreaRect(poly_np)
            (center_x, center_y), (w_rect, h_rect), rotation_angle = rect
            w = max(w_rect, h_rect)
            h = min(w_rect, h_rect)
            aspect_ratio = w / h if h > 0 else 0.0
            
            # Step 2: Mask depth extraction
            mask_np = np.array(mask, dtype=np.uint8)
            if mask_np.shape != depth_map.shape:
                mask_np = cv2.resize(mask_np, (depth_map.shape[1], depth_map.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask_bool = mask_np > 0
            depth_inside = depth_map[mask_bool]
            
            if len(depth_inside) > 0:
                depth_mean = np.mean(depth_inside)
                depth_std = float(np.std(depth_inside))
                depth_var = float(np.var(depth_inside))
                depth_range = float(np.max(depth_inside) - np.min(depth_inside))
            else:
                depth_std = 0.0
                depth_range = 0.0
            
            # Step 3: Gradient features
            gx, gy = np.gradient(depth_map)
            if len(depth_inside) > 0:
                gx_mask = gx[mask_bool]
                gy_mask = gy[mask_bool]
                avg_gradient = float(np.mean(np.sqrt(gx_mask**2 + gy_mask**2)))
            else:
                avg_gradient = 0.0
            
            # Step 4: Bounding box ratio (for top vs front)
            x1, y1, x2, y2 = bbox
            bbox_w = x2 - x1
            bbox_h = y2 - y1
            bbox_ratio = bbox_w / bbox_h if bbox_h > 0 else 0.0
            
            # Step 5: Build rules and classify view
            score_perspective = 0.0
            score_flat = 0.0
            
            # Perspective rules
            if depth_std and depth_std > 250:
                score_perspective += 0.4
            if polygon_corners and polygon_corners >= 6:
                score_perspective += 0.3
            if avg_gradient > 40:
                score_perspective += 0.3
            
            # Flat rules
            if depth_std and depth_std < 150:
                score_flat += 0.5
            if polygon_corners and polygon_corners <= 5:
                score_flat += 0.5
            
            # Determine view type and confidence
            if score_perspective > score_flat:
                view_type = "perspective"
                confidence = min(score_perspective, 1.0)
            else:
                # Distinguish top vs front
                if bbox_ratio > 1.3:
                    view_type = "top"
                elif bbox_ratio < 0.8:
                    view_type = "front"
                else:
                    # If ratio is ~1, check aspect ratio from minAreaRect
                    if aspect_ratio > 1.2:
                        view_type = "top"
                    else:
                        view_type = "front"
                confidence = min(score_flat, 1.0)
        
        # Return all fields
        return {
            "is_valid": is_valid,
            "issues": issues,
            "recommendations": recommendations,
            "view_type": view_type,
            "confidence": confidence,
            "aspect_ratio": aspect_ratio,
            "depth_std": depth_std,
            "depth_range": depth_range,
            "polygon_corners": polygon_corners
        }
