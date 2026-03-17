from ultralytics import YOLO

def main():
  modal = YOLO("runs/detect/train/weights/best.pt")
  source = "coco128/images/train2017/"
  results = modal.predict(
    source=source,
    show=False,
    save=True,
    conf=0.25,
    imgsz=320,
    device="cpu"
  )
  
if __name__ == "__main__":
  main()