import cv2
import numpy as np
from typing import Dict, Any, Optional, List
from pathlib import Path
import torch

class Segmentor:
    def __init__(self, sam_checkpoint_path: Optional[str] = None, model_type: str = "vit_b"):
        self.predictor = None
        if sam_checkpoint_path:
            try:
                from segment_anything import sam_model_registry, SamPredictor
                sam_checkpoint = Path(sam_checkpoint_path)
                if sam_checkpoint.exists():
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    print(f"Loading SAM from {sam_checkpoint_path} on {device}")
                    sam = sam_model_registry[model_type](checkpoint=str(sam_checkpoint))
                    sam.to(device=device)
                    self.predictor = SamPredictor(sam)
            except Exception as e:
                print(f"Failed to load SAM: {e}")
    
    def segment(
        self, 
        image: np.ndarray, 
        bbox: Optional[List[float]] = None,
        save_debug: bool = False,
        output_dir: str = "outputs"
    ) -> Dict[str, Any]:
        result = {
            "mask": None,
            "contour": None,
            "polygon": None,
            "mask_area": None,
            "segmentation_confidence": None
        }
        
        if not self.predictor or not bbox:
            return result
        
        # Convert image from BGR to RGB for SAM
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Run SAM
        self.predictor.set_image(image_rgb)
        masks, scores, logits = self.predictor.predict(
            box=np.array(bbox),
            multimask_output=False
        )
        
        mask = masks[0]
        result["mask"] = mask.astype(np.uint8).tolist()
        result["segmentation_confidence"] = float(scores[0])
        
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if contours:
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            result["contour"] = largest_contour.squeeze().tolist()
            result["mask_area"] = float(cv2.contourArea(largest_contour))
            
            # Polygon approximation
            epsilon = 0.01 * cv2.arcLength(largest_contour, True)
            polygon = cv2.approxPolyDP(largest_contour, epsilon, True)
            result["polygon"] = polygon.squeeze().tolist()
        
        if save_debug:
            self._save_debug_images(image, bbox, mask, largest_contour if contours else None, output_dir)
        
        return result
    
    def _save_debug_images(
        self,
        image: np.ndarray,
        bbox: List[float],
        mask: np.ndarray,
        contour: Optional[np.ndarray] = None,
        output_dir: str = "outputs"
    ):
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save original
        cv2.imwrite(str(output_path / "original.jpg"), image)
        
        # Save bbox image
        bbox_image = image.copy()
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(bbox_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite(str(output_path / "bbox.jpg"), bbox_image)
        
        # Save mask
        cv2.imwrite(str(output_path / "mask.png"), (mask * 255).astype(np.uint8))
        
        # Save polygon overlay
        overlay_image = image.copy()
        if contour is not None:
            if len(contour.shape) == 1:
                contour = contour.reshape(-1, 1, 2)
            cv2.drawContours(overlay_image, [contour], -1, (0, 255, 0), 2)
        cv2.imwrite(str(output_path / "polygon.jpg"), overlay_image)
