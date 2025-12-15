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

function normalizePersianDigits(text) {
  const map = {
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
  };
  return text.replace(/[۰-۹٠-٩]/g, (d) => map[d] || d);
}

function extractPlateFromText(text) {
  if (!text) return "";
  
  // تمیزسازی
  text = text.replace(/\s+/g, "");
  text = normalizePersianDigits(text);
  
  // استخراج الگوهای پلاک ایرانی
  // فرمت: XX Y XXX ایران YY  یا  XX حرف XXX YY
  
  const lines = text.split('\n').map(l => l.trim()).filter(l => l);
  
  // جستجوی اعداد و حروف
  const allText = lines.join('');
  const cleaned = allText.replace(/[^\u0600-\u06FF0-9A-Za-z]/g, '');
  
  // اگر حداقل 4 کاراکتر داریم و شامل عدد باشه
  if (cleaned.length >= 4 && /\d/.test(cleaned)) {
    return cleaned;
  }
  
  return "";
}

async function findPlateInVehicle(vehicleCrop, outDir, vehicleIndex) {
  console.log(`   🔍 Searching entire vehicle for plate text...`);
  
  const results = [];
  
  // استراتژی 1: کل خودرو
  try {
    const result1 = await scanRegion(vehicleCrop, "full vehicle");
    if (result1) results.push({ source: "Full", text: result1 });
  } catch(e) {}
  
  // استراتژی 2: نصف پایین خودرو (جایی که معمولاً پلاک هست)
  try {
    const h = vehicleCrop.bitmap.height;
    const bottomHalf = vehicleCrop.clone().crop(0, Math.floor(h * 0.5), vehicleCrop.bitmap.width, Math.floor(h * 0.5));
    const result2 = await scanRegion(bottomHalf, "bottom half");
    if (result2) results.push({ source: "Bottom", text: result2 });
  } catch(e) {}
  
  // استراتژی 3: یک سوم پایینی
  try {
    const h = vehicleCrop.bitmap.height;
    const bottomThird = vehicleCrop.clone().crop(0, Math.floor(h * 0.65), vehicleCrop.bitmap.width, Math.floor(h * 0.35));
    const result3 = await scanRegion(bottomThird, "bottom third");
    if (result3) results.push({ source: "Bottom 1/3", text: result3 });
  } catch(e) {}
  
  // نمایش نتایج
  console.log(`   📊 Scan results:`);
  results.forEach(r => {
    console.log(`      ${r.source}: "${r.text}"`);
  });
  
  if (results.length === 0) return "";
  
  // انتخاب بهترین نتیجه (طولانی‌ترین)
  const best = results.sort((a, b) => {
    // اولویت به نتایجی که هم عدد هم حرف دارند
    const aScore = (a.text.match(/\d/g) || []).length + (a.text.match(/[\u0600-\u06FF]/g) || []).length * 2;
    const bScore = (b.text.match(/\d/g) || []).length + (b.text.match(/[\u0600-\u06FF]/g) || []).length * 2;
    return bScore - aScore;
  })[0];
  
  console.log(`   ✅ Best match: "${best.text}" (${best.source})`);
  return best.text;
}

async function scanRegion(img, label) {
  const minHeight = 120;
  if (img.bitmap.height < minHeight) {
    const scale = minHeight / img.bitmap.height;
    img.scale(scale, Jimp.RESIZE_BICUBIC);
  }
  
  // پیش‌پردازش قوی
  img.greyscale().contrast(0.8).normalize();
  
  // threshold
  img.scan(0, 0, img.bitmap.width, img.bitmap.height, function (x, y, idx) {
    const gray = this.bitmap.data[idx];
    const val = gray > 120 ? 255 : 0;
    this.bitmap.data[idx] = val;
    this.bitmap.data[idx + 1] = val;
    this.bitmap.data[idx + 2] = val;
  });
  
  // sharpen
  img.convolute([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]);
  
  const tempPath = path.join(__dirname, "output", `temp_${Date.now()}.jpg`);
  await img.writeAsync(tempPath);
  
  try {
    const { data } = await Tesseract.recognize(tempPath, "fas+eng", {
      tessedit_char_whitelist: "۰۱۲۳۴۵۶۷۸۹0123456789ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی",
      logger: () => {}
    });
    
    fs.unlinkSync(tempPath);
    const extracted = extractPlateFromText(data.text);
    return extracted;
  } catch (err) {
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
  return { tensor: imageToTensor(img, INPUT_SIZE), img };
}

function xywh2xyxy(cx, cy, w, h) {
  return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
}

function scaleBack(x1, y1, x2, y2, imgW, imgH) {
  return [x1 * imgW / INPUT_SIZE, y1 * imgH / INPUT_SIZE, x2 * imgW / INPUT_SIZE, y2 * imgH / INPUT_SIZE];
}

function boxIoU(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter);
}

function centerDist(a, b) {
  const ax = (a.x1 + a.x2) / 2, ay = (a.y1 + a.y2) / 2;
  const bx = (b.x1 + b.x2) / 2, by = (b.y1 + b.y2) / 2;
  return Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2);
}

function strongNMS(dets, iouT = 0.45, cT = 40) {
  const sorted = [...dets].sort((a, b) => b.conf - a.conf);
  const final = [];
  while (sorted.length) {
    const best = sorted.shift();
    final.push(best);
    for (let i = sorted.length - 1; i >= 0; i--) {
      if (sorted[i].cls === best.cls && 
          (boxIoU(best, sorted[i]) > iouT || centerDist(best, sorted[i]) < cT)) {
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
    const x = data[0 * n + i], y = data[1 * n + i];
    const w = data[2 * n + i], h = data[3 * n + i];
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
  const line = `${plate},${new Date().toISOString()},${conf.toFixed(4)},${image}\n`;
  if (!exists) {
    await fs.promises.writeFile(CSV_PATH, "plate,timestamp,confidence,image\n" + line);
  } else {
    await fs.promises.appendFile(CSV_PATH, line);
  }
}

async function main() {
  const [, , inputPathArg, outDirArg] = process.argv;
  if (!inputPathArg) {
    console.log("Usage: node final_ocr.js <input_image> [output_dir]");
    return;
  }

  const inputPath = path.isAbsolute(inputPathArg) ? inputPathArg : path.join(__dirname, inputPathArg);
  const outDir = outDirArg ? (path.isAbsolute(outDirArg) ? outDirArg : path.join(__dirname, outDirArg)) 
                           : path.join(__dirname, "output");

  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

  console.log("🚗 Loading YOLO model...");
  const sessionV = await ort.InferenceSession.create(VEHICLE_MODEL_PATH);

  console.log("📸 Processing:", path.basename(inputPath));
  const { tensor, img } = await loadImageToTensor(inputPath);
  const feeds = {};
  feeds[sessionV.inputNames[0]] = tensor;

  const vehOut = await sessionV.run(feeds);
  const vehTensor = vehOut[sessionV.outputNames[0]] || Object.values(vehOut)[0];

  let dets = decodeVehicle(vehTensor);
  dets = dets.filter((d) => VEHICLE_CLASS_IDS.includes(d.cls));
  dets = strongNMS(dets);

  console.log(`✅ Found ${dets.length} vehicle(s)\n`);

  const csvSet = await loadCSV();
  let index = 1;
  
  for (const d of dets) {
    console.log(`🚙 Vehicle ${index}/${dets.length} (confidence: ${(d.conf * 100).toFixed(1)}%)`);
    
    let [vx1, vy1, vx2, vy2] = scaleBack(d.x1, d.y1, d.x2, d.y2, img.bitmap.width, img.bitmap.height);
    vx1 = Math.max(0, Math.round(vx1));
    vy1 = Math.max(0, Math.round(vy1));
    vx2 = Math.min(img.bitmap.width - 1, Math.round(vx2));
    vy2 = Math.min(img.bitmap.height - 1, Math.round(vy2));
    
    const vehicleCrop = img.clone().crop(vx1, vy1, vx2 - vx1, vy2 - vy1);
    console.log(`   📏 Vehicle size: ${vx2 - vx1}x${vy2 - vy1}px`);
    
    // ذخیره تصویر خودرو
    const vehiclePath = path.join(outDir, `vehicle_${index}.jpg`);
    await vehicleCrop.writeAsync(vehiclePath);

    const plateText = await findPlateInVehicle(vehicleCrop, outDir, index);

    if (plateText && !csvSet.has(plateText)) {
      await appendCSV(plateText, d.conf, `vehicle_${index}.jpg`);
      csvSet.add(plateText);
      console.log(`   💾 Saved to CSV\n`);
    } else if (!plateText) {
      console.log(`   ⚠️  No plate text detected\n`);
    } else {
      console.log(`   🔁 Duplicate (skipped)\n`);
    }

    index++;
  }
  
  console.log("🎉 Processing complete!");
  console.log(`📊 Total vehicles: ${dets.length}`);
  console.log(`💾 Unique plates: ${csvSet.size}`);
}

main().catch(console.error);
