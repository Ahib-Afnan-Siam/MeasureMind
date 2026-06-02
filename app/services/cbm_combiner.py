from typing import List, Optional, Tuple, Dict, Any
from app.schemas.response import MeasureResponse
from app.services.cbm_engine import CBMEngine


def _pick_best(candidates: List[Tuple[float, float]]) -> Tuple[Optional[float], float]:
    """Pick the value with the highest confidence when a dimension comes from multiple views.

    candidates: list of (value_mm, confidence).
    returns: (best_value_mm | None, best_confidence)
    """
    best_value: Optional[float] = None
    best_conf: float = -1.0
    for value, conf in candidates:
        if value is None:
            continue
        c = conf if conf is not None else 0.0
        if c > best_conf:
            best_value = value
            best_conf = c
    return best_value, (best_conf if best_conf >= 0 else 0.0)


def _agreement_score(values: List[float]) -> Optional[float]:
    """Cross-check: how well the same dimension agrees across views.

    1.0 = perfect match, 0.0 = large disagreement. A value close to 1
    means the scale (mm_per_pixel) is consistent between the images.
    """
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    if mean <= 0:
        return None
    max_dev = max(abs(v - mean) for v in vals) / mean
    return max(0.0, 1.0 - max_dev)


def combine_views(results: List[MeasureResponse]) -> Dict[str, Any]:
    """Merge multiple single-view results into a full L x W x H + CBM.

    Ideal input: one top view (L, W) + one front/side view (H).
    """
    length_c: List[Tuple[float, float]] = []
    width_c: List[Tuple[float, float]] = []
    height_c: List[Tuple[float, float]] = []
    used_views: List[Optional[str]] = []

    for r in results:
        used_views.append(r.view_type)
        if r.dimensions is None:
            continue
        dc = r.dimension_confidence
        if r.dimensions.length_mm is not None:
            length_c.append((r.dimensions.length_mm, dc.length if dc else 0.0))
        if r.dimensions.width_mm is not None:
            width_c.append((r.dimensions.width_mm, dc.width if dc else 0.0))
        if r.dimensions.height_mm is not None:
            height_c.append((r.dimensions.height_mm, dc.height if dc else 0.0))

    length_mm, lc = _pick_best(length_c)
    width_mm, wc = _pick_best(width_c)
    height_mm, hc = _pick_best(height_c)

    cbm = CBMEngine.calculate(length_mm, width_mm, height_mm)

    # Determine status
    present = [d for d in (length_mm, width_mm, height_mm) if d is not None]
    if len(present) == 3:
        status = "complete"
    elif len(present) == 0:
        status = "measurement_failed"
    else:
        status = "partial_measurement"

    missing = []
    if length_mm is None:
        missing.append("length")
    if width_mm is None:
        missing.append("width")
    if height_mm is None:
        missing.append("height")

    return {
        "status": status,
        "views_used": used_views,
        "dimensions_mm": {
            "length": length_mm,
            "width": width_mm,
            "height": height_mm,
        },
        "dimension_confidence": {
            "length": lc,
            "width": wc,
            "height": hc,
        },
        "missing_dimensions": missing,
        # How well the same dimension agrees across the two views (scale sanity check)
        "cross_check": {
            "length_agreement": _agreement_score([v for v, _ in length_c]),
            "width_agreement": _agreement_score([v for v, _ in width_c]),
            "height_agreement": _agreement_score([v for v, _ in height_c]),
        },
        "cbm": cbm,
    }