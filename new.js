import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import ort from "onnxruntime-node";
import Jimp from "jimp";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MODEL_PATH = path.join(
  __dirname,
  "YOLOv8m_Iran_license_plate_detection.onnx"
);

// مدل رو با imgsz=224 اکسپورت کردی
const INPUT_SIZE = 224;

// آستانه رو پایین می‌آریم که مطمئن شیم چیزی می‌بینیم
const CONF_THRESH = 0.1;
const NMS_IOU_THRESH = 0.45;

// --------------------- utils ---------------------

async function loadImageToTensor(imagePath) {
  const img = await Jimp.read(imagePath);
  const originalWidth = img.bitmap.width;
  const originalHeight = img.bitmap.height;

  const resized = img.clone().resize(INPUT_SIZE, INPUT_SIZE);
  const data = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  let idx = 0;

  resized.scan(0, 0, INPUT_SIZE, INPUT_SIZE, function (x, y, offset) {
    const r = this.bitmap.data[offset + 0] / 255;
    const g = this.bitmap.data[offset + 1] / 255;
    const b = this.bitmap.data[offset + 2] / 255;
    data[idx] = r;
    data[idx + INPUT_SIZE * INPUT_SIZE] = g;
    data[idx + 2 * INPUT_SIZE * INPUT_SIZE] = b;
    idx++;
  });

  const tensor = new ort.Tensor("float32", data, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  return { tensor, img, originalWidth, originalHeight };
}

function xywh2xyxy(cx, cy, w, h) {
  const x1 = cx - w / 2;
  const y1 = cy - h / 2;
  const x2 = cx + w / 2;
  const y2 = cy + h / 2;
  return [x1, y1, x2, y2];
}

function scaleToOriginal(x1, y1, x2, y2, originalW, originalH) {
  const scaleX = originalW / INPUT_SIZE;
  const scaleY = originalH / INPUT_SIZE;
  return [x1 * scaleX, y1 * scaleY, x2 * scaleX, y2 * scaleY];
}

function boxIoU(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);

  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const interArea = interW * interH;

  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);

  const union = areaA + areaB - interArea;
  if (union <= 0) return 0;
  return interArea / union;
}

function nms(detections, iouThresh = 0.45) {
  const dets = [...detections].sort((a, b) => b.conf - a.conf);
  const keep = [];
  while (dets.length > 0) {
    const best = dets.shift();
    keep.push(best);
    for (let i = dets.length - 1; i >= 0; i--) {
      const d = dets[i];
      const iou = boxIoU(best, d);
      if (iou > iouThresh) {
        dets.splice(i, 1);
      }
    }
  }
  return keep;
}

// ---------------- YOLO decode (برای مدل تک‌کلاس) ----------------

// خروجی مدل را generically دیکود می‌کنیم
function decodeYoloOutput(outputTensor, confThresh = 0.1) {
  const { dims, data } = outputTensor;
  console.log("YOLO raw dims:", dims);
  if (dims.length !== 3) {
    throw new Error("Unexpected YOLO output dims: " + dims);
  }

  const [b, d1, d2] = dims;
  if (b !== 1) throw new Error("Only batch=1 supported");

  let numPred, numChannels, layout;

  if (d1 <= 16 && d2 > 16) {
    // [1, C, N]
    numChannels = d1;
    numPred = d2;
    layout = "CHW";
  } else if (d2 <= 16 && d1 > 16) {
    // [1, N, C]
    numChannels = d2;
    numPred = d1;
    layout = "NCH";
  } else {
    // اکثر مدل‌های yolov8:nc=1 -> [1, 5, N] یا [1, N, 5]
    // اما این مدل ممکنه 6 کاناله باشه
    if (d1 < d2) {
      numChannels = d1;
      numPred = d2;
      layout = "CHW";
    } else {
      numChannels = d2;
      numPred = d1;
      layout = "NCH";
    }
  }

  console.log(
    `Decoded layout: ${layout}, numChannels=${numChannels}, numPred=${numPred}`
  );

  if (numChannels < 5 || numChannels > 8) {
    console.warn(
      `Weird channel count (${numChannels}), but trying to decode anyway.`
    );
  }

  const detections = [];

  for (let i = 0; i < numPred; i++) {
    let x, y, w, h;
    let conf = 0;

    if (layout === "CHW") {
      x = data[0 * numPred + i];
      y = data[1 * numPred + i];
      w = data[2 * numPred + i];
      h = data[3 * numPred + i];

      if (numChannels === 5) {
        conf = data[4 * numPred + i];
      } else if (numChannels >= 6) {
        const obj = data[4 * numPred + i];
        const clsScore = data[5 * numPred + i];
        // ترکیب objectness و کلاس
        conf = obj * clsScore;
      }
    } else {
      const base = i * numChannels;
      x = data[base + 0];
      y = data[base + 1];
      w = data[base + 2];
      h = data[base + 3];

      if (numChannels === 5) {
        conf = data[base + 4];
      } else if (numChannels >= 6) {
        const obj = data[base + 4];
        const clsScore = data[base + 5];
        conf = obj * clsScore;
      }
    }

    // اگر مقدار خیلی عجیب است، کمی clamp
    if (Number.isNaN(conf)) continue;

    if (conf < confThresh) continue;

    const [x1, y1, x2, y2] = xywh2xyxy(x, y, w, h);
    detections.push({
      cx: x,
      cy: y,
      w,
      h,
      x1,
      y1,
      x2,
      y2,
      conf,
    });
  }

  console.log("Decoded detections (before NMS):", detections.length);
  if (detections.length > 0) {
    console.log("Sample det[0]:", detections[0]);
  }

  return detections;
}

// ---------------- main ----------------

async function main() {
  const [, , inputPathArg, outputDirArg] = process.argv;
  if (!inputPathArg) {
    console.error("Usage: node new.js <input-image> [output-dir]");
    process.exit(1);
  }

  const inputPath = path.isAbsolute(inputPathArg)
    ? inputPathArg
    : path.join(__dirname, inputPathArg);

  const outputDir = outputDirArg
    ? path.isAbsolute(outputDirArg)
      ? outputDirArg
      : path.join(__dirname, outputDirArg)
    : path.join(__dirname, "output");

  if (!fs.existsSync(inputPath)) {
    console.error("❌ Input image not found:", inputPath);
    process.exit(1);
  }

  if (!fs.existsSync(MODEL_PATH)) {
    console.error("❌ ONNX model not found:", MODEL_PATH);
    process.exit(1);
  }

  if (!fs.existsSync(outputDir)) {
    fs.mkdirSync(outputDir, { recursive: true });
  }

  console.log("📥 Loading model:", MODEL_PATH);
  const session = await ort.InferenceSession.create(MODEL_PATH);

  console.log("📷 Loading image:", inputPath);
  const { tensor, img, originalWidth, originalHeight } =
    await loadImageToTensor(inputPath);

  const feeds = {};
  feeds[session.inputNames[0]] = tensor;

  console.log("🧠 Running inference...");
  const results = await session.run(feeds);
  const outputTensor = results[session.outputNames[0]] || Object.values(results)[0];

  console.log("YOLO output dims:", outputTensor.dims);

  console.log("🔍 Decoding detections...");
  const allDetections = decodeYoloOutput(outputTensor, CONF_THRESH);

  if (allDetections.length === 0) {
    console.log("⛔ No plates detected (after decoding).");
    return;
  }

  console.log("📦 Raw detections:", allDetections.length);

  const finalDetections = nms(allDetections, NMS_IOU_THRESH);
  console.log("✅ After NMS:", finalDetections.length);

  if (finalDetections.length === 0) {
    console.log("⛔ No plates left after NMS.");
    return;
  }

  const meta = [];
  let idx = 1;

  for (const det of finalDetections) {
    const [sx1, sy1, sx2, sy2] = scaleToOriginal(
      det.x1,
      det.y1,
      det.x2,
      det.y2,
      originalWidth,
      originalHeight
    );

    let x1 = Math.max(0, Math.round(sx1));
    let y1 = Math.max(0, Math.round(sy1));
    let x2 = Math.min(originalWidth - 1, Math.round(sx2));
    let y2 = Math.min(originalHeight - 1, Math.round(sy2));

    const w = Math.max(1, x2 - x1);
    const h = Math.max(1, y2 - y1);

    const crop = img.clone().crop(x1, y1, w, h);
    const outFile = path.join(outputDir, `plate_${idx}.jpg`);
    await crop.writeAsync(outFile);

    console.log(
      `💾 Saved plate_${idx}.jpg at [${x1},${y1},${x2},${y2}] conf=${det.conf.toFixed(
        3
      )}`
    );

    meta.push({
      file: `plate_${idx}.jpg`,
      box: { x1, y1, x2, y2 },
      conf: det.conf,
    });

    idx++;
  }

  const metaPath = path.join(outputDir, "detections.json");
  fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2), "utf-8");
  console.log("📝 Saved metadata:", metaPath);
  console.log("🎉 Done.");
}

main().catch((err) => {
  console.error("❌ Error:", err);
});
