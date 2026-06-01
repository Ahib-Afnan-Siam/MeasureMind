from typing import Dict, Any, List


class ValidityEngine:
    def __init__(self):
        pass
    
    def validate(self, detections: List[Dict[str, Any]], view_analysis: Dict[str, Any]) -> Dict[str, Any]:
        issues = []
        is_valid = view_analysis.get("is_valid", False)
        confidence = 0.8
        
        if not detections:
            issues.append("No objects detected in the image")
            is_valid = False
            confidence = 0.3
        elif len(detections) > 1:
            issues.append("Multiple objects detected - focusing on the largest one")
            confidence = 0.6
        
        issues.extend(view_analysis.get("issues", []))
        
        return {
            "is_valid": is_valid,
            "issues": issues,
            "confidence": confidence
        }


VALIDITY_RULES = {
    "top": {
        "length": True,
        "width": True,
        "height": False
    },
    "front": {
        "length": True,
        "width": False,
        "height": True
    },
    "side": {
        "length": False,
        "width": True,
        "height": True
    },
    "perspective": {
        "length": True,
        "width": True,
        "height": True
    }
}

MIN_VIEW_CONFIDENCE = 0.65


class MeasurementValidityEngine:
    def __init__(self):
        pass
    
    def evaluate(self, view_type: str, view_confidence: float) -> Dict[str, Any]:
        if view_confidence < MIN_VIEW_CONFIDENCE:
            return {
                "measurable_dimensions": [],
                "missing_dimensions": ["length", "width", "height"],
                "status": "uncertain_view",
                "validity_score": 0.0
            }
        
        if view_type not in VALIDITY_RULES:
            return {
                "measurable_dimensions": [],
                "missing_dimensions": ["length", "width", "height"],
                "status": "measurement_failed",
                "validity_score": 0.0
            }
        
        rule = VALIDITY_RULES[view_type]
        measurable = []
        missing = []
        
        dimension_order = ["length", "width", "height"]
        for d in dimension_order:
            if rule.get(d, False):
                measurable.append(d)
            else:
                missing.append(d)
        
        if len(missing) == 0:
            status = "complete"
        elif len(measurable) > 0 and len(missing) > 0:
            status = "partial_measurement"
        else:
            status = "measurement_failed"
        
        validity_score = view_confidence * (len(measurable) / 3)
        
        return {
            "measurable_dimensions": measurable,
            "missing_dimensions": missing,
            "status": status,
            "validity_score": validity_score
        }
