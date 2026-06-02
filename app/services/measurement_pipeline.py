import cv2
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path

from app.services.detector import ObjectDetector
from app.services.segmentor import Segmentor
from app.services.depth import DepthEstimator
from app.services.view_analysis import ViewAnalyzer
from app.services.validity_engine import MeasurementValidityEngine
from app.services.reference_scaling import ReferenceScaling
from app.services.dimension_engine import DimensionEngine
from app.services.confidence_engine import ConfidenceEngine
from app.services.cbm_engine import CBMEngine
from app.services.response_builder import ResponseBuilder
from app.schemas.response import MeasureResponse


class MeasurementPipeline:
    def __init__(self):
        self.detector = ObjectDetector()
        self.segmentor = Segmentor(sam_checkpoint_path="models/sam/sam_vit_b.pth", model_type="vit_b")
        self.depth_estimator = DepthEstimator(model_type="DPT_Hybrid")
        self.view_analyzer = ViewAnalyzer()
        self.validity_engine = MeasurementValidityEngine()
        self.reference_scaling = ReferenceScaling()
        self.dimension_engine = DimensionEngine()
        self.confidence_engine = ConfidenceEngine()
        self.cbm_engine = CBMEngine()
        self.response_builder = ResponseBuilder()

    def run(
        self,
        image: np.ndarray,
        reference_name: Optional[str] = None,
        manual_mm_per_pixel: Optional[float] = None,
        save_debug: bool = False,
        debug_dir: str = "outputs",
        force_view: Optional[str] = None
    ) -> MeasureResponse:
        # Step 1: Detection
        detections = self.detector.detect(image)
        if not detections:
            return self.response_builder.build(None, None, None, None, None, None, None)
        
        main_det = detections[0]
        
        # Step 2: Segmentation
        seg_result = self.segmentor.segment(image, main_det["bbox"], save_debug=save_debug, output_dir=debug_dir)
        
        # Step 3: Depth Estimation
        depth_result = self.depth_estimator.estimate_depth(image)
        if save_debug:
            self.depth_estimator.save_debug_outputs(
                image, depth_result["depth_map"], main_det["bbox"], output_dir=debug_dir
            )
        
        # Step 4: View Analysis
        view_result = self.view_analyzer.analyze(
            image,
            polygon=seg_result["polygon"],
            mask=seg_result["mask"],
            depth_map=depth_result["depth_map"],
            bbox=main_det["bbox"]
        )

        # If the caller knows which view this image is (e.g. the TOP slot vs the
        # SIDE slot in the UI), trust that over the unreliable depth-based guess.
        if force_view:
            view_result["view_type"] = force_view
            view_result["confidence"] = max(view_result.get("confidence") or 0.0, 0.9)

        # Step 5: Validity Check
        validity_result = self.validity_engine.evaluate(
            view_result["view_type"],
            view_result["confidence"]
        )
        
        # Step 6: Reference Scaling
        scaling_result = None
        mm_per_pixel = None
        if reference_name or manual_mm_per_pixel:
            # For now, use the object's contour as a placeholder
            ref_contour = np.array(seg_result["contour"]) if seg_result["contour"] else np.array([])
            scaling_result = self.reference_scaling.compute_scale(
                reference_name=reference_name if reference_name else "manual",
                reference_contour=ref_contour,
                manual_mm_per_pixel=manual_mm_per_pixel
            )
            mm_per_pixel = scaling_result["mm_per_pixel"]
        
        # Step 7: Dimension Calculation
        dimension_result = None
        contour = np.array(seg_result["contour"]) if seg_result["contour"] else None
        dimension_result = self.dimension_engine.calculate(
            contour=contour,
            depth_map=depth_result["depth_map"],
            view_type=view_result["view_type"],
            mm_per_pixel=mm_per_pixel
        )
        
        # Step 8: Confidence Calculation
        confidence_result = self.confidence_engine.calculate(
            detection_confidence=main_det["confidence"],
            segmentation_confidence=seg_result["segmentation_confidence"],
            scale_confidence=scaling_result["scale_confidence"] if scaling_result else 1.0,
            view_confidence=view_result["confidence"],
            view_type=view_result["view_type"],
            depth_range=view_result["depth_range"]
        )
        
        # Step 9: CBM Calculation
        cbm = None
        if dimension_result:
            cbm = self.cbm_engine.calculate(
                length_mm=dimension_result["length_mm"],
                width_mm=dimension_result["width_mm"],
                height_mm=dimension_result["height_mm"]
            )
        
        # Build final response
        return self.response_builder.build(
            detection_result=detections,
            segmentation_result=seg_result,
            view_result=view_result,
            validity_result=validity_result,
            dimension_result=dimension_result,
            confidence_result=confidence_result,
            cbm=cbm
        )