from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import cv2
import numpy as np
from io import BytesIO
from PIL import Image

from app.schemas.response import MeasureResponse
from app.services.measurement_pipeline import MeasurementPipeline
from app.services.cbm_combiner import combine_views


router = APIRouter(prefix="/api/v1/measure", tags=["measure"])
pipeline = MeasurementPipeline()


def _read_image(contents: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR image.

    .convert("RGB") guards against RGBA / grayscale inputs that would
    otherwise crash cv2.cvtColor(..., COLOR_RGB2BGR).
    """
    image = Image.open(BytesIO(contents)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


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


@router.post("/cbm")
async def measure_cbm(
    top_image: UploadFile = File(...),       # provides Length + Width
    side_image: UploadFile = File(...),      # provides Height (front or side view)
    manual_mm_per_pixel: float = Form(...),  # both images must share the same scale
    save_debug: bool = Form(False),
):
    """Two-image measurement: merge views into full L x W x H + CBM."""
    try:
        img_top = _read_image(await top_image.read())
        img_side = _read_image(await side_image.read())

        # Run the existing pipeline on each image independently
        res_top = pipeline.run(
            img_top, manual_mm_per_pixel=manual_mm_per_pixel, save_debug=save_debug
        )
        res_side = pipeline.run(
            img_side, manual_mm_per_pixel=manual_mm_per_pixel, save_debug=save_debug
        )

        # Combine both views into a complete measurement
        return combine_views([res_top, res_side])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))