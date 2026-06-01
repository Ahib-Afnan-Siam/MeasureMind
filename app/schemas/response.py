from pydantic import BaseModel
from typing import List, Optional, Dict, Any

# Response Status Constants
COMPLETE = "complete"
PARTIAL = "partial_measurement"
FAILED = "measurement_failed"
INVALID = "invalid_reference"
LOW_CONFIDENCE = "low_confidence"


class Dimensions(BaseModel):
    length_mm: Optional[float]
    width_mm: Optional[float]
    height_mm: Optional[float]


class DimensionConfidence(BaseModel):
    length: float
    width: float
    height: float


class MeasureResponse(BaseModel):
    request_id: Optional[str]
    status: str
    reason: Optional[str]
    object_class: Optional[str]
    view_type: Optional[str]
    dimensions: Optional[Dimensions]
    dimension_confidence: Optional[DimensionConfidence]
    measurable_dimensions: Optional[List[str]]
    missing_dimensions: Optional[List[str]]
    cbm: Optional[float]
    overall_confidence: Optional[float]
    confidence_grade: Optional[str]


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]


class SegmentationResult(BaseModel):
    mask: Optional[List[List[int]]] = None
    bbox: Optional[List[float]] = None
    contour: Optional[List[List[float]]] = None
    polygon: Optional[List[List[float]]] = None
    mask_area: Optional[float] = None
    segmentation_confidence: Optional[float] = None


class DepthResult(BaseModel):
    depth_map: Optional[List[List[float]]] = None
    focal_length: Optional[float] = None


class ViewAnalysisResult(BaseModel):
    is_valid: Optional[bool] = True
    issues: Optional[List[str]] = []
    recommendations: Optional[List[str]] = []
    view_type: Optional[str] = None
    confidence: Optional[float] = None
    aspect_ratio: Optional[float] = None
    depth_std: Optional[float] = None
    depth_range: Optional[float] = None
    polygon_corners: Optional[int] = None


class ValidityResult(BaseModel):
    measurable_dimensions: List[str]
    missing_dimensions: List[str]
    status: str
    validity_score: float


class ReferenceScalingResult(BaseModel):
    reference_name: Optional[str]
    pixel_width: Optional[float]
    pixel_height: Optional[float]
    real_width_mm: Optional[float]
    real_height_mm: Optional[float]
    mm_per_pixel_x: Optional[float]
    mm_per_pixel_y: Optional[float]
    mm_per_pixel: Optional[float]
    scale_confidence: Optional[float]


class DimensionResult(BaseModel):
    length_mm: Optional[float]
    width_mm: Optional[float]
    height_mm: Optional[float]
    length_confidence: Optional[float]
    width_confidence: Optional[float]
    height_confidence: Optional[float]
    status: Optional[str]


class ConfidenceResult(BaseModel):
    length_confidence: Optional[float]
    width_confidence: Optional[float]
    height_confidence: Optional[float]
    overall_confidence: Optional[float]
    confidence_grade: Optional[str]


class MeasurementResponse(BaseModel):
    success: bool
    message: str
    detections: Optional[List[Detection]] = None
    segmentation: Optional[SegmentationResult] = None
    depth: Optional[DepthResult] = None
    view_analysis: Optional[ViewAnalysisResult] = None
    validity: Optional[ValidityResult] = None
    reference_scaling: Optional[ReferenceScalingResult] = None
    dimensions: Optional[DimensionResult] = None
    confidence: Optional[ConfidenceResult] = None
    metadata: Optional[Dict[str, Any]] = None
