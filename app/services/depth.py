import cv2
import numpy as np
from typing import Dict, Any, Optional, List
import torch
from pathlib import Path


class DepthEstimator:
    def __init__(self, model_type: str = "DPT_Hybrid"):
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform
    
    def estimate_depth(self, image: np.ndarray) -> Dict[str, Any]:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(img).to(self.device)
        
        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        depth_map = prediction.cpu().numpy()
        return {
            "depth_map": depth_map,
            "focal_length": None
        }
    
    def save_debug_outputs(
        self,
        image: np.ndarray,
        depth_map: np.ndarray,
        bbox: Optional[List[float]] = None,
        output_dir: str = "outputs"
    ) -> Dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Normalize depth for visualization
        depth_norm = cv2.normalize(
            depth_map, None, 0, 255, cv2.NORM_MINMAX
        )
        depth_norm = depth_norm.astype(np.uint8)
        
        # Save depth image
        cv2.imwrite(str(output_path / "depth.jpg"), depth_norm)
        
        # Save raw depth map
        np.save(str(output_path / "depth_map.npy"), depth_map)
        
        # Create and save depth overlay
        heatmap = cv2.applyColorMap(depth_norm, cv2.COLORMAP_MAGMA)
        overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
        cv2.imwrite(str(output_path / "depth_overlay.jpg"), overlay)
        
        # Crop to bbox if available
        carton_depth = None
        depth_std = None
        depth_range = None
        
        if bbox:
            x1, y1, x2, y2 = map(int, bbox)
            # Ensure bbox is within image bounds
            h, w = depth_map.shape
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            carton_depth = depth_map[y1:y2, x1:x2]
            np.save(str(output_path / "carton_depth.npy"), carton_depth)
            
            # Calculate metrics
            depth_std = float(np.std(carton_depth))
            depth_range = float(carton_depth.max() - carton_depth.min())
        
        # Return metrics
        return {
            "depth_std": depth_std,
            "depth_range": depth_range,
            "depth_shape": list(depth_map.shape)
        }
