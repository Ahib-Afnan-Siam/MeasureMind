import uuid
from typing import Dict, Any, Optional
from app.schemas.response import (
    MeasureResponse, Dimensions, DimensionConfidence,
    COMPLETE, PARTIAL, FAILED, LOW_CONFIDENCE
)


class ResponseBuilder:
    @staticmethod
    def build(
        detection_result: Optional[Dict[str, Any]],
        segmentation_result: Optional[Dict[str, Any]],
        view_result: Optional[Dict[str, Any]],
        validity_result: Optional[Dict[str, Any]],
        dimension_result: Optional[Dict[str, Any]],
        confidence_result: Optional[Dict[str, Any]],
        cbm: Optional[float]
    ) -> MeasureResponse:
        request_id = str(uuid.uuid4())
        
        # Determine status
        if detection_result is None or not detection_result:
            return MeasureResponse(
                request_id=request_id,
                status=FAILED,
                reason="object_not_detected"
            )
        
        main_det = detection_result[0] if len(detection_result) > 0 else None
        if not main_det:
            return MeasureResponse(
                request_id=request_id,
                status=FAILED,
                reason="object_not_detected"
            )
        
        # Calculate actual missing dimensions (those measurable but not present)
        measurable_dims = validity_result.get("measurable_dimensions", []) if validity_result else []
        actual_missing = []
        if dimension_result:
            for dim in measurable_dims:
                key = f"{dim}_mm"
                if dimension_result.get(key) is None:
                    actual_missing.append(dim)
        
        status = COMPLETE
        reason = None
        
        if len(actual_missing) > 0:
            status = PARTIAL
        missing_dims = actual_missing
        
        overall_confidence = confidence_result.get("overall_confidence", 0.0) if confidence_result else 0.0
        
        if overall_confidence < 0.60:
            status = LOW_CONFIDENCE
        
        dimensions = None
        if dimension_result:
            dimensions = Dimensions(
                length_mm=dimension_result.get("length_mm"),
                width_mm=dimension_result.get("width_mm"),
                height_mm=dimension_result.get("height_mm")
            )
        
        dim_conf = DimensionConfidence(
            length=confidence_result.get("length_confidence", 0.0) if confidence_result else 0.0,
            width=confidence_result.get("width_confidence", 0.0) if confidence_result else 0.0,
            height=confidence_result.get("height_confidence", 0.0) if confidence_result else 0.0
        )
        
        return MeasureResponse(
            request_id=request_id,
            status=status,
            reason=reason,
            object_class=main_det.get("class_name"),
            view_type=view_result.get("view_type") if view_result else None,
            dimensions=dimensions,
            dimension_confidence=dim_conf,
            measurable_dimensions=validity_result.get("measurable_dimensions") if validity_result else [],
            missing_dimensions=missing_dims,
            cbm=cbm,
            overall_confidence=overall_confidence,
            confidence_grade=confidence_result.get("confidence_grade") if confidence_result else None
        )
