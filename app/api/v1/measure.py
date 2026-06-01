from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import cv2
import numpy as np
from io import BytesIO
from PIL import Image

from app.schemas.response import MeasureResponse
from app.services.measurement_pipeline import MeasurementPipeline


router = APIRouter(prefix="/api/v1/measure", tags=["measure"])
pipeline = MeasurementPipeline()


@router.post("", response_model=MeasureResponse)
async def measure_image(
    file: UploadFile = File(...),
    reference_name: str = Form(None),
    manual_mm_per_pixel: float = Form(None),
    save_debug: bool = Form(False)
) -> MeasureResponse:
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        result = pipeline.run(
            image,
            reference_name=reference_name,
            manual_mm_per_pixel=manual_mm_per_pixel,
            save_debug=save_debug
        )
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
