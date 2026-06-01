from ultralytics import YOLO

print("=== Testing YOLO Models ===")

# Test pretrained YOLOv8x
print("\n1. Loading pretrained YOLOv8x...")
model_pretrained = YOLO("yolov8x.pt")
print("   Pretrained model loaded!")
print("   Class names:", model_pretrained.names)

# Test custom model
print("\n2. Loading custom best.pt...")
model_custom = YOLO("models/best/best.pt")
print("   Custom model loaded!")
print("   Class names:", model_custom.names)

print("\n=== Test Complete ===")
