import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
from app.services.measurement_pipeline import MeasurementPipeline


def main():
    sample_image_path = Path("tests/WhatsApp Image 2026-06-01 at 3.51.30 PM.jpeg")
    
    if not sample_image_path.exists():
        print(f"Sample image not found: {sample_image_path}")
        return
    
    print("=== Running Full Pipeline Test (Phase 11) ===")
    
    # Load image
    image = cv2.imread(str(sample_image_path))
    if image is None:
        print("Failed to load image")
        return
    
    print("1. Image loaded successfully!")
    
    # Run pipeline
    pipeline = MeasurementPipeline()
    result = pipeline.run(
        image,
        manual_mm_per_pixel=0.15,
        save_debug=True
    )
    
    print("\nFinal Response:")
    print(result.model_dump_json(indent=2))
    
    # Save final response
    with open("outputs/final_response.json", "w") as f:
        f.write(result.model_dump_json(indent=2))
    
    print("\n   All Phase 11 deliverables saved to outputs/!")
    print("\n=== Phase 11 Test Complete ===")


if __name__ == "__main__":
    main()
