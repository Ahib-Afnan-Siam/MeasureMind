import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path


TARGET_CLASSES = {
    "box": [],
    "package": [],
    "carton": [],
    "book": [],
    "laptop": []
}

PRETRAINED_MODEL_PATH = "yolov8x.pt"
CUSTOM_MODEL_PATH = "models/best/best.pt"


def load_model(model_path):
    print(f"Loading model from {model_path}...")
    return YOLO(model_path)


def test_model(model, model_name):
    
    print(f"\n=== Testing {model_name} ===")
    
    print(f"Model class names: {model.names}")
    
    target_indices = {}
    for cls_name in TARGET_CLASSES.keys():
        for idx, name in model.names.items():
            if cls_name.lower() in name.lower():
                target_indices[cls_name] = idx
                print(f"  Found '{cls_name}' as class {idx} ({name})")
    
    return target_indices


def main():
    print("=" * 60)
    print("YOLO Detection Test Script")
    print("=" * 60)
    
    pretrained_model = load_model(PRETRAINED_MODEL_PATH)
    pretrained_targets = test_model(pretrained_model, "Pretrained YOLOv8x")
    
    print("\n" + "=" * 60)
    
    custom_model = load_model(CUSTOM_MODEL_PATH)
    custom_targets = test_model(custom_model, "Custom best.pt")
    
    print("\n" + "=" * 60)
    print("\nSummary:")
    print("Pretrained YOLOv8x target classes found:", pretrained_targets)
    print("Custom best.pt target classes found:", custom_targets)


if __name__ == "__main__":
    main()
