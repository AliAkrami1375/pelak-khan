from ultralytics import YOLO

def main():
    print("📥 در حال لود / دانلود مدل yolov8n.pt ...")
    model = YOLO("yolov8n.pt") 
    print("🧠 در حال اکسپورت به ONNX ...")
    onnx_path = model.export(
        format="onnx",     
        imgsz=640,         
        opset=12,      
        dynamic=True,     
        simplify=True
    )

    print("✅ اکسپورت کامل شد!")
    print("📄 مسیر فایل ONNX:", onnx_path)

if __name__ == "__main__":
    main()
