import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import ort from "onnxruntime-node";
import Jimp from "jimp";
import Tesseract from "tesseract.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const VEHICLE_MODEL_PATH = path.join(__dirname, "yolov8n.onnx");
const CSV_PATH = path.join(__dirname, "plates.csv");
const INPUT_SIZE = 640;

const VEHICLE_CLASS_IDS = [2, 3, 5, 7];
const CONF_THRESH = 0.25;

function normalizePlate(text) {
  if (!text) return "";
  text = text.replace(/\s+/g, "");
  const map = {
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
  };
  text = text.replace(/[۰-۹٠-٩]/g, (d) => map[d] || d);
  text = text.replace(/[^\u0600-\u06FFA-Za-z0-9]/g, "");
  return text;
}

async function ocrVehicleForPlate(cropImg) {
  console.log(`   Vehicle size: ${cropImg.bitmap.width}x${cropImg.bitmap.height}`);
  
  // فقط قسمت پایین خودرو رو بگیریم (جایی که معمولاً پلاک هست)
  const bottomHeight = Math.round(cropImg.bitmap.height * 0.3); // 30% پایین
  const bottomCrop = cropImg.clone().crop(
    0,
    cropImg.bitmap.height - bottomHeight,
    cropImg.bitmap.width,
    bottomHeight
  );
  
  console.log(`   Bottom crop: ${bottomCrop.bitmap.width}x${bottomCrop.bitmap.height}`);
  
  // افزایش اندازه
  if (bottomCrop.bitmap.height < 150) {
    const scale = 150 / bottomCrop.bitmap.height;
    bottomCrop.scale(scale, Jimp.RESIZE_BICUBIC);
  }
  
  // پیش‌پردازش
  bottomCrop.greyscale().contrast(0.8).normalize();
  
  // threshold
  bottomCrop.scan(0, 0, bottomCrop.bitmap.width, bottomCrop.bitmap.height, function (x, y, idx) {
    const gray = this.bitmap.data[idx];
    const val = gray > 128 ? 255 : 0;
    this.bitmap.data[idx] = val;
    this.bitmap.data[idx + 1] = val;
    this.bitmap.data[idx + 2] = val;
  });
  
  // شارپ
  const kernel = [[0, -1, 0], [-1, 5, -1], [0, -1, 0]];
  bottomCrop.convolute(kernel);
  
  const tempPath = path.join(__dirname, "output", `temp_ocr_${Date.now()}.jpg`);
  await bottomCrop.writeAsync(tempPath);
  
  try {
    const { data } = await Tesseract.recognize(tempPath, "fas+eng", {
      tessedit_char_whitelist:
        "۰۱۲۳۴۵۶۷۸۹0123456789ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی",
      logger: (m) => {
        if (m.status === "recognizing text") {
          process.stdout.write(`\r   📖 OCR: ${(m.progress * 100).toFixed(0)}%`);
        }
      },
    });
    
    process.stdout.write('\r'); // clear progress
    console.log(`   📝 Raw OCR: "${data.text.trim()}"`);
    
    const plate = normalizePlate(data.text);
    console.log(`   ✅ Cleaned: "${plate}"`);
    
    fs.unlinkSync(tempPath);
    return plate;
  } catch (err) {
    console.error("   ❌ OCR Error:", err.message);
    if (fs.existsSync(tempPath)) fs.unlinkSync(tempPath);
    return "";
  }
}

function imageToTensor(img, size) {
  const resized = img.clone().resize(size, size);
  const data = new Float32Array(3 * size * size);
  let idx = 0;
  resized.scan(0, 0, size, size, function (x, y, offset) {
    const r = this.bitmap.data[offset + 0] / 255;
    const g = this.bitmap.data[offset + 1] / 255;
    const b = this.bitmap.data[offset + 2] / 255;
    data[idx] = r;
    data[idx + size * size] = g;
    data[idx + 2 * size * size] = b;
    idx++;
  });
  return new ort.Tensor("float32", data, [1, 3, size, size]);
}

async function loadImageToTensor(imagePath) {
  const img = await Jimp.read(imagePath);
  const tensor = imageToTensor(img, INPUT_SIZE);
  return { tensor, img };
}

function xywh2xyxy(cx, cy, w, h) {
  return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
}

function scaleBack(x1, y1, x2, y2, imgW, imgH) {
  const sx = imgW / INPUT_SIZE;
  const sy = imgH / INPUT_SIZE;
  return [x1 * sx, y1 * sy, x2 * sx, y2 * sy];
}

function boxIoU(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / (areaA + areaB - inter);
}

function centerDist(a, b) {
  const ax = (a.x1 + a.x2) / 2;
  const ay = (a.y1 + a.y2) / 2;
  const bx = (b.x1 + b.x2) / 2;
  const by = (b.y1 + b.y2) / 2;
  return Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2);
}

function strongNMS(dets, iouT = 0.45, cT = 40) {
  const sorted = [...dets].sort((a, b) => b.conf - a.conf);
  const final = [];
  while (sorted.length) {
    const best = sorted.shift();
    final.push(best);
    for (let i = sorted.length - 1; i >= 0; i--) {
      const d = sorted[i];
      if (d.cls !== best.cls) continue;
      if (boxIoU(best, d) > iouT || centerDist(best, d) < cT) {
        sorted.splice(i, 1);
      }
    }
  }
  return final;
}

function decodeVehicle(outputTensor) {
  const { dims, data } = outputTensor;
  const [b, c, n] = dims;
  const out = [];
  for (let i = 0; i < n; i++) {
    const x = data[0 * n + i];
    const y = data[1 * n + i];
    const w = data[2 * n + i];
    const h = data[3 * n + i];
    let bestScore = 0, bestCls = -1;
    for (let cls = 0; cls < 80; cls++) {
      const s = data[(4 + cls) * n + i];
      if (s > bestScore) {
        bestScore = s;
        bestCls = cls;
      }
    }
    if (bestScore < CONF_THRESH) continue;
    const [x1, y1, x2, y2] = xywh2xyxy(x, y, w, h);
    out.push({ x1, y1, x2, y2, cls: bestCls, conf: bestScore });
  }
  return out;
}

async function loadCSV() {
  try {
    const txt = await fs.promises.readFile(CSV_PATH, "utf8");
    const lines = txt.split(/\r?\n/).slice(1);
    return new Set(lines.map((l) => l.split(",")[0].trim()).filter(Boolean));
  } catch {
    return new Set();
  }
}

async function appendCSV(plate, conf, image) {
  const exists = fs.existsSync(CSV_PATH);
  const line = `${plate},${new Date().toISOString()},${conf},${image}\n`;
  if (!exists) {
    await fs.promises.writeFile(
      CSV_PATH,
      "plate,timestamp,confidence,image\n" + line
    );
  } else {
    await fs.promises.appendFile(CSV_PATH, line);
  }
}

function cleanPlate(t) {
  return t.replace(/[^0-9\u06F0-\u06F9\u0660-\u0669\u0600-\u06FFA-Za-z]/g, "");
}

async function main() {
  const [, , inputPathArg, outDirArg] = process.argv;
  if (!inputPathArg) {
    console.log("Usage: node ocr_direct.js <input_image> [output_dir]");
    return;
  }

  const inputPath = path.isAbsolute(inputPathArg)
    ? inputPathArg
    : path.join(__dirname, inputPathArg);

  const outDir = outDirArg
    ? path.isAbsolute(outDirArg)
      ? outDirArg
      : path.join(__dirname, outDirArg)
    : path.join(__dirname, "output");

  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

  console.log("🚗 Loading YOLO model...");
  const sessionV = await ort.InferenceSession.create(VEHICLE_MODEL_PATH);

  console.log("📸 Processing image:", inputPath);
  const { tensor, img } = await loadImageToTensor(inputPath);
  const feeds = {};
  feeds[sessionV.inputNames[0]] = tensor;

  const vehOut = await sessionV.run(feeds);
  const vehTensor = vehOut[sessionV.outputNames[0]] || Object.values(vehOut)[0];

  let dets = decodeVehicle(vehTensor);
  dets = dets.filter((d) => VEHICLE_CLASS_IDS.includes(d.cls));
  dets = strongNMS(dets);

  console.log(`✅ Found ${dets.length} vehicles\n`);

  const csvSet = await loadCSV();

  let index = 1;
  for (const d of dets) {
    console.log(`🚙 Processing vehicle ${index}/${dets.length}...`);
    
    let [vx1, vy1, vx2, vy2] = scaleBack(
      d.x1, d.y1, d.x2, d.y2,
      img.bitmap.width, img.bitmap.height
    );
    vx1 = Math.max(0, Math.round(vx1));
    vy1 = Math.max(0, Math.round(vy1));
    vx2 = Math.min(img.bitmap.width - 1, Math.round(vx2));
    vy2 = Math.min(img.bitmap.height - 1, Math.round(vy2));
    
    const vw = vx2 - vx1;
    const vh = vy2 - vy1;
    const vehicleCrop = img.clone().crop(vx1, vy1, vw, vh);
    
    // ذخیره crop خودرو
    const vehiclePath = path.join(outDir, `vehicle_${index}.jpg`);
    await vehicleCrop.writeAsync(vehiclePath);

    const plateText = await ocrVehicleForPlate(vehicleCrop);

    if (plateText && !csvSet.has(plateText)) {
      await appendCSV(plateText, d.conf, `vehicle_${index}.jpg`);
      csvSet.add(plateText);
      console.log(`   💾 Saved to CSV\n`);
    } else if (!plateText) {
      console.log(`   ⚠️ Empty OCR result\n`);
    } else {
      console.log(`   🔁 Duplicate plate\n`);
    }

    index++;
  }
  
  console.log("🎉 Done!");
}

main().catch(console.error);
