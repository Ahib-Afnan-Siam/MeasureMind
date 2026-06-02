# from fastapi import APIRouter, UploadFile, File, Form, HTTPException
# import cv2
# import numpy as np
# from io import BytesIO
# from PIL import Image
# from typing import List, Optional

# from app.schemas.response import MeasureResponse
# from app.services.measurement_pipeline import MeasurementPipeline
# from app.services.cbm_combiner import combine_views
# from app.services.reference_scaling import mm_per_pixel_from_bbox
# from app.services.card_detector import CardDetector


# router = APIRouter(prefix="/api/v1/measure", tags=["measure"])
# pipeline = MeasurementPipeline()
# card_detector = CardDetector()


# def _read_image(contents: bytes) -> np.ndarray:
#     """Decode uploaded bytes into a BGR image.

#     .convert("RGB") guards against RGBA / grayscale inputs that would
#     otherwise crash cv2.cvtColor(..., COLOR_RGB2BGR).
#     """
#     image = Image.open(BytesIO(contents)).convert("RGB")
#     return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


# def _parse_bbox(s: Optional[str]) -> Optional[List[float]]:
#     """Parse a 'x1,y1,x2,y2' string into four floats, or None if empty."""
#     if not s or not s.strip():
#         return None
#     parts = [float(p) for p in s.replace(" ", "").split(",")]
#     if len(parts) != 4:
#         raise ValueError("bbox must be 'x1,y1,x2,y2'")
#     return parts


# def _resolve_card_bbox(image: np.ndarray, manual_bbox: Optional[List[float]]):
#     """Pick the card bbox to use and report its source.

#     Priority: user-marked box (manual fallback) wins; otherwise auto-detect.
#     Returns (bbox, source) where source is 'manual' | 'auto' | None.
#     """
#     if manual_bbox is not None:
#         return manual_bbox, "manual"
#     auto = card_detector.detect(image)
#     if auto is not None:
#         return auto, "auto"
#     return None, None


# @router.post("", response_model=MeasureResponse)
# async def measure_image(
#     file: UploadFile = File(...),
#     reference_name: str = Form(None),
#     manual_mm_per_pixel: float = Form(None),
#     save_debug: bool = Form(False),
# ) -> MeasureResponse:
#     """Single-image measurement (returns up to 2 of 3 dimensions)."""
#     try:
#         image = _read_image(await file.read())
#         result = pipeline.run(
#             image,
#             reference_name=reference_name,
#             manual_mm_per_pixel=manual_mm_per_pixel,
#             save_debug=save_debug,
#         )
#         return result
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.post("/detect-card")
# async def detect_card(file: UploadFile = File(...)):
#     """Auto-detect the reference card in one image. Used by the UI to show
#     where the card was found (so the user can confirm or correct it)."""
#     try:
#         image = _read_image(await file.read())
#         bbox = card_detector.detect(image)
#         return {
#             "found": bbox is not None,
#             "bbox": bbox,  # [x1,y1,x2,y2] in original-image pixels, or null
#             "model_available": card_detector.available,
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.post("/cbm")
# async def measure_cbm(
#     top_image: UploadFile = File(...),        # provides Length + Width
#     side_image: UploadFile = File(...),       # provides Height
#     reference_name: str = Form("credit_card"),
#     top_ref_bbox: str = Form(None),           # optional manual card bbox "x1,y1,x2,y2"
#     side_ref_bbox: str = Form(None),          # optional manual card bbox "x1,y1,x2,y2"
#     save_debug: bool = Form(False),
# ):
#     """Two-image CBM with reference card.

#     For each image the card bbox is resolved as: user-marked box if provided,
#     otherwise auto-detected with card.pt. The card's pixel size + its real
#     size give that image's own scale (mm/pixel).
#     """
#     try:
#         img_top = _read_image(await top_image.read())
#         img_side = _read_image(await side_image.read())

#         top_box, top_src = _resolve_card_bbox(img_top, _parse_bbox(top_ref_bbox))
#         side_box, side_src = _resolve_card_bbox(img_side, _parse_bbox(side_ref_bbox))

#         if top_box is None or side_box is None:
#             missing = "top" if top_box is None else "side"
#             raise HTTPException(
#                 status_code=422,
#                 detail=f"No reference card found in the {missing} image. "
#                        f"Please draw a box around the card manually.",
#             )

#         top_scale = mm_per_pixel_from_bbox(reference_name, top_box)
#         side_scale = mm_per_pixel_from_bbox(reference_name, side_box)

#         # We know which slot is which, so force the view instead of guessing:
#         #   top slot  -> "top"   (Length + Width)
#         #   side slot -> "front" (Length + Height)
#         res_top = pipeline.run(
#             img_top, manual_mm_per_pixel=top_scale, save_debug=save_debug, force_view="top"
#         )
#         res_side = pipeline.run(
#             img_side, manual_mm_per_pixel=side_scale, save_debug=save_debug, force_view="front"
#         )

#         out = combine_views([res_top, res_side])
#         out["reference"] = reference_name
#         out["scale_used"] = {"top_mm_per_px": top_scale, "side_mm_per_px": side_scale}
#         out["card_source"] = {"top": top_src, "side": side_src}
#         out["card_bbox"] = {"top": top_box, "side": side_box}
#         return out
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))




from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import cv2
import numpy as np
from io import BytesIO
from PIL import Image
from typing import List, Optional

from app.schemas.response import MeasureResponse
from app.services.measurement_pipeline import MeasurementPipeline
from app.services.cbm_combiner import combine_views
from app.services.reference_scaling import mm_per_pixel_from_bbox
from app.services.card_detector import CardDetector


router = APIRouter(prefix="/api/v1/measure", tags=["measure"])
pipeline = MeasurementPipeline()
card_detector = CardDetector()


def _read_image(contents: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR image.

    .convert("RGB") guards against RGBA / grayscale inputs that would
    otherwise crash cv2.cvtColor(..., COLOR_RGB2BGR).
    """
    image = Image.open(BytesIO(contents)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _parse_bbox(s: Optional[str]) -> Optional[List[float]]:
    """Parse a 'x1,y1,x2,y2' string into four floats, or None if empty."""
    if not s or not s.strip():
        return None
    parts = [float(p) for p in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be 'x1,y1,x2,y2'")
    return parts


def _resolve_card_bbox(image: np.ndarray, manual_bbox: Optional[List[float]]):
    """Pick the card bbox to use and report its source.

    Priority: user-marked box (manual fallback) wins; otherwise auto-detect.
    Returns (bbox, source) where source is 'manual' | 'auto' | None.
    """
    if manual_bbox is not None:
        return manual_bbox, "manual"
    auto = card_detector.detect(image)
    if auto is not None:
        return auto, "auto"
    return None, None


@router.post("", response_model=MeasureResponse)
async def measure_image(
    file: UploadFile = File(...),
    reference_name: str = Form(None),
    manual_mm_per_pixel: float = Form(None),
    save_debug: bool = Form(False),
) -> MeasureResponse:
    """Single-image measurement (returns up to 2 of 3 dimensions)."""
    try:
        image = _read_image(await file.read())
        result = pipeline.run(
            image,
            reference_name=reference_name,
            manual_mm_per_pixel=manual_mm_per_pixel,
            save_debug=save_debug,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/detect-card")
async def detect_card(file: UploadFile = File(...)):
    """Auto-detect the reference card in one image. Used by the UI to show
    where the card was found (so the user can confirm or correct it)."""
    try:
        image = _read_image(await file.read())
        bbox = card_detector.detect(image)
        return {
            "found": bbox is not None,
            "bbox": bbox,  # [x1,y1,x2,y2] in original-image pixels, or null
            "model_available": card_detector.available,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/cbm")
async def measure_cbm(
    top_image: UploadFile = File(...),        # provides Length + Width
    side_image: UploadFile = File(...),       # provides Height
    reference_name: str = Form("credit_card"),
    top_ref_bbox: str = Form(None),           # optional manual card bbox "x1,y1,x2,y2"
    side_ref_bbox: str = Form(None),          # optional manual card bbox "x1,y1,x2,y2"
    save_debug: bool = Form(False),
):
    """Two-image CBM with reference card.

    For each image the card bbox is resolved as: user-marked box if provided,
    otherwise auto-detected with card.pt. The card's pixel size + its real
    size give that image's own scale (mm/pixel).
    """
    try:
        img_top = _read_image(await top_image.read())
        img_side = _read_image(await side_image.read())

        top_box, top_src = _resolve_card_bbox(img_top, _parse_bbox(top_ref_bbox))
        side_box, side_src = _resolve_card_bbox(img_side, _parse_bbox(side_ref_bbox))

        if top_box is None or side_box is None:
            missing = "top" if top_box is None else "side"
            raise HTTPException(
                status_code=422,
                detail=f"No reference card found in the {missing} image. "
                       f"Please draw a box around the card manually.",
            )

        top_scale = mm_per_pixel_from_bbox(reference_name, top_box)
        side_scale = mm_per_pixel_from_bbox(reference_name, side_box)

        # We know which slot is which, so force the view instead of guessing:
        #   top slot  -> "top"   (Length + Width)
        #   side slot -> "front" (Length + Height)
        res_top = pipeline.run(
            img_top, manual_mm_per_pixel=top_scale, save_debug=save_debug, force_view="top"
        )
        res_side = pipeline.run(
            img_side, manual_mm_per_pixel=side_scale, save_debug=save_debug, force_view="front"
        )

        out = combine_views([res_top, res_side])
        out["reference"] = reference_name
        out["scale_used"] = {"top_mm_per_px": top_scale, "side_mm_per_px": side_scale}
        out["card_source"] = {"top": top_src, "side": side_src}
        out["card_bbox"] = {"top": top_box, "side": side_box}
        return out
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Maps a view label to the pipeline view it should be forced to.
# Both "front" and "side" yield Height; "top" yields Length + Width.
_VIEW_ALIASES = {
    "top": "top",
    "front": "front",
    "side": "front",
}


@router.post("/cbm-multi")
async def measure_cbm_multi(
    images: List[UploadFile] = File(...),     # one or more photos of the SAME box
    views: Optional[List[str]] = Form(None),  # per-image view label: "top" | "front" | "side"
    reference_name: str = Form("credit_card"),
    ref_bboxes: Optional[List[str]] = Form(None),  # optional per-image manual card bbox "x1,y1,x2,y2"
    save_debug: bool = Form(False),
):
    """Measure a box from any number of photos and return full L x W x H + CBM.

    Works with 2 images today (top + front) and scales to more views later
    without any client change. Each image carries its own reference card, so
    each gets its own scale (mm/pixel).

    Form fields:
      images[]     : the photos (repeat the field for each image)
      views[]      : view label per image, same order as images.
                     If omitted, defaults to top, front, side, side, ...
      ref_bboxes[] : optional manual card box per image ("x1,y1,x2,y2").
                     Leave an item empty to auto-detect that image's card.
      reference_name : reference object key (default "credit_card")
    """
    try:
        n = len(images)
        if n == 0:
            raise HTTPException(status_code=422, detail="No images provided.")

        # Default view labels when the client does not send any.
        default_views = ["top", "front"] + ["side"] * max(0, n - 2)
        if not views:
            views = default_views[:n]
        if len(views) != n:
            raise HTTPException(
                status_code=422,
                detail=f"'views' count ({len(views)}) must match images count ({n}).",
            )
        if ref_bboxes and len(ref_bboxes) != n:
            raise HTTPException(
                status_code=422,
                detail=f"'ref_bboxes' count ({len(ref_bboxes)}) must match images count ({n}).",
            )

        results = []
        per_image = []

        for i, up in enumerate(images):
            img = _read_image(await up.read())

            manual = _parse_bbox(ref_bboxes[i]) if ref_bboxes else None
            box, src = _resolve_card_bbox(img, manual)
            if box is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"No reference card found in image #{i + 1} "
                           f"({up.filename}). Send a manual bbox for it.",
                )

            scale = mm_per_pixel_from_bbox(reference_name, box)
            force_view = _VIEW_ALIASES.get((views[i] or "").lower(), "front")

            res = pipeline.run(
                img, manual_mm_per_pixel=scale, save_debug=save_debug, force_view=force_view
            )
            results.append(res)
            per_image.append({
                "index": i,
                "filename": up.filename,
                "view": views[i],
                "card_source": src,
                "mm_per_px": scale,
            })

        out = combine_views(results)
        out["reference"] = reference_name
        out["image_count"] = n
        out["per_image"] = per_image
        return out
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))