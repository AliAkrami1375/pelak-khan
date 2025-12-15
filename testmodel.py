import onnxruntime as ort
from PIL import Image
import numpy as np

MODEL_PATH = "yolov8n.onnx"

def preprocess(image_path, size=640):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((size, size))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, 0)
    return arr

def main():
    print("📥 loading ONNX model...")
    session = ort.InferenceSession(MODEL_PATH)
    print("🔍 model inputs:", [i.name for i in session.get_inputs()])
    print("🔍 model outputs:", [o.name for o in session.get_outputs()])
    img_tensor = preprocess("test.jpg", 640)
    outputs = session.run(None, {session.get_inputs()[0].name: img_tensor})
    print("✅ inference done, output shape(s):", [o.shape for o in outputs])

if __name__ == "__main__":
    main()
