from ultralytics import YOLO

model = YOLO("models/best/best.pt")
print("Model task:", model.task)
