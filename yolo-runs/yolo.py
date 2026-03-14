from ultralytics import YOLO

model = YOLO('yolov8n-cls.pt')  # load a pretrained model (recommended for training)

model.train(data=r"C:\Users\renee\OneDrive\Desktop\waste segre",
            epochs=5, imgsz=64)
