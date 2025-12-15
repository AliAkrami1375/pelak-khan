from ultralytics import YOLO

model = YOLO("YOLOv8m_Iran_license_plate_detection.pt")

path = model.export(format="onnx")
print(path)
