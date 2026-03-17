from ultralytics import YOLO

# Load pretrained YOLOv8 nano model (small & fast)
model = YOLO("yolov8n.pt")

# Train on COCO128 dataset
model.train(
    data="data.yaml",  # path to dataset config
    epochs=1,         # increase later (50–100 for better results)
    imgsz=320          # image size
)