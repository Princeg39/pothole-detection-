from ultralytics import YOLO

# Load a pre-trained YOLOv8 model
model = YOLO("yolov8n.pt")  # small version, fast for local systems

# Train the model
model.train(
    data="data.yaml",  # path to your dataset config
    epochs=30,
    imgsz=640,
    batch=8,
)
