import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import ort from "onnxruntime-node";
import Jimp from "jimp";
import Tesseract from "tesseract.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const VEHICLE_MODEL_PATH = path.join(__dirname, "yolov8n.onnx");
const PLATE_MODEL_PATH = path.join(__dirname, "license_plate_yolov8n.onnx");
const CSV_PATH = path.join(__dirname, "plates.csv");
const INPUT_SIZE = 640;

const VEHICLE_CLASS_IDS = [2, 3, 5, 7];
const CONF_THRESH = 0.25;

// OCR PaddleOCR setup
const OCR_DIR = path.join(__dirname, "ocr");
const OCR_REC_MODEL_PATH = path.join(OCR_DIR, "rec.onnx");
const OCR_DICT_PATH = path.join(OCR_DIR, "dict.txt");

let ocrSession = null;
let ocrDict = null;

async function loadOcrDict() {
  if (ocrDict) return ocrDict;
  const txt = await fs.promises.readFile(OCR_DICT_PATH, "utf8");
  ocrDict = txt.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  return ocrDict;
}

async function loadOcrSession() {
  if (ocrSession) return ocrSession;
  if (!fs.existsSync(OCR_REC_MODEL_PATH)) {
    throw new Error("OCR rec.onnx not found");
  }
  ocrSession = await ort.InferenceSession.create(OCR_REC_MODEL_PATH);
  return ocrSession;
}

function normalizePersianDigits(text) {
  if (!text) return "";
  const map = {
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
  };
  return text.replace(/[۰-۹٠-٩]/g, (d) => map[d] || d);
}

function cleanPlateText(text) {
  if (!text) return "";
  text = text.replace(/\s+/g, "");
  text = normalizePersianDigits(text);
  // فقط حروف فارسی، اعداد انگلیسی و حروف لاتین
  text = text.replace(/[^\u0600-\u06FF0-9A-Za-z]/g, "");
  return text;
}

function isValidPlate(text) {
  if (!text || text.length < 4) return false;
  
  // پلاک ایرانی باید حداقل چند عدد داشته باشه
  const digitCount = (text.match(/[0-9]/g) || []).length;
  const persianCount = (text.match(/[\u0600-\u06FF]/g) || []).length;
  
  // پلاک ایرانی: حداقل 2 عدد یا ترکیب عدد و حرف فارسی
  return digitCount >= 2 || (digitCount >= 1 && persianCount >= 1);
}

async function preprocessForPaddleOCR(imagePath) {
  const img = await Jimp.read(imagePath);
  
  // افزایش اندازه
  const minHeight = 48;
  if (img.bitmap.height < minHeight) {
    const scale = minHeight / img.bitmap.height;
    img.scale(scale);
  }
  
  img.greyscale().contrast(0.6).normalize();
  
  const targetH = 48;
  const scale = targetH / img.bitmap.height;
  const targetW = Math.max(1, Math.round(img.bitmap.width * scale));
  img.resize(targetW, targetH, Jimp.RESIZE_BICUBIC);

  const data = new Float32Array(3 * targetH * targetW);
  let idx = 0;
  img.scan(0, 0, targetW, targetH, function (x, y, offset) {
    const r = this.bitmap.data[offset] / 255;
    const g = this.bitmap.data[offset + 1] / 255;
    const b = this.bitmap.data[offset + 2] / 255;
    data[idx] = r;
    data[idx + targetH * targetW] = g;
    data[idx + 2 * targetH * targetW] = b;
    idx++;
  });

  return new ort.Tensor("float32", data, [1, 3, targetH, targetW]);
}

function ctcDecode(logits, dictChars) {
  const dims = logits.dims;
  const data = logits.data;
  if (dims.length !== 3) return "";
  
  let T, C, isTC;
  if (dims[1] > dims[2]) {
    T = dims[1];
    C = dims[2];
    isTC = true;
  } else {
    C = dims[1];
    T = dims[2];
    isTC = false;
  }
  
  const blankIndex = C - 1;
  const seq = [];
  for (let t = 0; t < T; t++) {
    let bestIdx = 0, bestVal = -Infinity;
    for (let c = 0; c < C; c++) {
      const idx = isTC ? t * C + c : c * T + t;
      if (data[idx] > bestVal) {
        bestVal = data[idx];
        bestIdx = c;
      }
    }
    seq.push(bestIdx);
  }
  
  let last = null;
  const outIdx = [];
  for (const idx of seq) {
    if (idx === blankIndex || idx === last) {
      last = idx;
      continue;
    }
    outIdx.push(idx);
    last = idx;
  }
  
  let text = "";
  for (const i of outIdx) {
    if (i >= 0 && i < dictChars.length) {
      text += dictChars[i];
    }
  }
  return text.trim();
}

async function ocrWithPaddle(imagePath) {
  try {
    const sess = await loadOcrSession();
    const dictChars = await loadOcrDict();
    const input = await preprocessForPaddleOCR(imagePath);
    const feeds = {};
    feeds[sess.inputNames[0]] = input;
    const out = await sess.run(feeds);
    const logits = out[sess.outputNames[0]] || Object.values(out)[0];
    const raw = ctcDecode(logits, dictChars);
    return cleanPlateText(raw);
  } catch (err) {
    return "";
  }
}

async function ocrWithTesseract(imagePath, config = {}) {
  try {
    const img = await Jimp.read(imagePath);
    
    // افزایش اندازه برای OCR بهتر
    const minHeight = config.minHeight || 120;
    if (img.bitmap.height < minHeight) {
      const scale = minHeight / img.bitmap.height;
      img.scale(scale, Jimp.RESIZE_BICUBIC);
    }
    
    // پیش‌پردازش
    img.greyscale().contrast(0.7).normalize();
    
    // threshold
    img.scan(0, 0, img.bitmap.width, img.bitmap.height, function (x, y, idx) {
      const gray = this.bitmap.data[idx];
      const val = gray > 128 ? 255 : 0;
      this.bitmap.data[idx] = val;
      this.bitmap.data[idx + 1] = val;
      this.bitmap.data[idx + 2] = val;
    });
    
    // sharpen
    img.convolute([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]);
    
    const tempPath = imagePath.replace('.jpg', '_temp.jpg');
    await img.writeAsync(tempPath);
    
    const { data } = await Tesseract.recognize(tempPath, "fas+eng", {
      tessedit_char_whitelist: "۰۱۲۳۴۵۶۷۸۹0123456789ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی",
      tessedit_pageseg_mode: Tesseract.PSM.SINGLE_LINE,
      logger: () => {}
    });
    
    fs.unlinkSync(tempPath);
    return cleanPlateText(data.text);
  } catch (err) {
    return "";
  }
}

async function multiOCR(imagePath) {
  console.log(`      🔍 Running multiple OCR engines...`);
  
  // اجرای همزمان OCR با روش‌های مختلف
  const [paddle, tesseract1, tesseract2] = await Promise.all([
    ocrWithPaddle(imagePath),
    ocrWithTesseract(imagePath, { minHeight: 100 }),
    ocrWithTesseract(imagePath, { minHeight: 150 })
  ]);
  
  const results = [
    { method: "PaddleOCR", text: paddle },
    { method: "Tesseract-100px", text: tesseract1 },
    { method: "Tesseract-150px", text: tesseract2 }
  ];
  
  // فیلتر نتایج معتبر
  const validResults = results.filter(r => isValidPlate(r.text));
  
  console.log(`      📊 Results:`);
  results.forEach(r => {
    const valid = isValidPlate(r.text) ? "✓" : "✗";
    console.log(`         ${valid} ${r.method}: "${r.text}"`);
  });
  
  if (validResults.length === 0) return "";
  
  // انتخاب طولانی‌ترین نتیجه معتبر
  const best = validResults.sort((a, b) => b.text.length - a.text.length)[0];
  console.log(`      ✅ Selected: "${best.text}" (${best.method})`);
  
  return best.text;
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

async function detectPlate(cropImg, session) {
  const tensor = imageToTensor(cropImg, INPUT_SIZE);
  const feeds = {};
  feeds[session.inputNames[0]] = tensor;
  const out = await session.run(feeds);
  const tensorOut = out[session.outputNames[0]] || Object.values(out)[0];
  const { dims, data } = tensorOut;
  const [b, c, n] = dims;
  let best = null;
  for (let i = 0; i < n; i++) {
    const x = data[0 * n + i];
    const y = data[1 * n + i];
    const w = data[2 * n + i];
    const h = data[3 * n + i];
    const conf = data[4 * n + i];
    if (conf < 0.25) continue;
    const [x1n, y1n, x2n, y2n] = xywh2xyxy(x, y, w, h);
    if (!best || conf > best.conf) {
      best = { x1n, y1n, x2n, y2n, conf };
    }
  }
  if (!best) return null;
  const [x1, y1, x2, y2] = scaleBack(best.x1n, best.y1n, best.x2n, best.y2n, 
                                      cropImg.bitmap.width, cropImg.bitmap.height);
  return { x1, y1, x2, y2, conf: best.conf };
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
    console.log("Usage: node detect_plates.js <input_image> [output_dir]");
    return;
  }

  const inputPath = path.isAbsolute(inputPathArg) ? inputPathArg : path.join(__dirname, inputPathArg);
  const outDir = outDirArg ? (path.isAbsolute(outDirArg) ? outDirArg : path.join(__dirname, outDirArg)) 
                           : path.join(__dirname, "output");

  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

  console.log("🚗 Loading YOLO models...");
  const sessionV = await ort.InferenceSession.create(VEHICLE_MODEL_PATH);
  const sessionP = await ort.InferenceSession.create(PLATE_MODEL_PATH);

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
    console.log(`🚙 Vehicle ${index}/${dets.length} (conf: ${(d.conf * 100).toFixed(1)}%)`);
    
    let [vx1, vy1, vx2, vy2] = scaleBack(d.x1, d.y1, d.x2, d.y2, img.bitmap.width, img.bitmap.height);
    vx1 = Math.max(0, Math.round(vx1));
    vy1 = Math.max(0, Math.round(vy1));
    vx2 = Math.min(img.bitmap.width - 1, Math.round(vx2));
    vy2 = Math.min(img.bitmap.height - 1, Math.round(vy2));
    
    const vehicleCrop = img.clone().crop(vx1, vy1, vx2 - vx1, vy2 - vy1);

    const plate = await detectPlate(vehicleCrop, sessionP);
    if (!plate) {
      console.log(`   ❌ No plate detected\n`);
      continue;
    }

    console.log(`   ✓ Plate found (conf: ${(plate.conf * 100).toFixed(1)}%)`);

    // افزودن padding زیاد برای گرفتن کل پلاک
    const paddingX = Math.round((plate.x2 - plate.x1) * 0.15);
    const paddingY = Math.round((plate.y2 - plate.y1) * 0.25);
    
    const px1 = Math.max(0, Math.round(vx1 + plate.x1 - paddingX));
    const py1 = Math.max(0, Math.round(vy1 + plate.y1 - paddingY));
    const px2 = Math.min(img.bitmap.width - 1, Math.round(vx1 + plate.x2 + paddingX));
    const py2 = Math.min(img.bitmap.height - 1, Math.round(vy1 + plate.y2 + paddingY));

    const pw = px2 - px1;
    const ph = py2 - py1;
    if (pw <= 0 || ph <= 0) continue;

    const plateCrop = img.clone().crop(px1, py1, pw, ph);
    const outName = `plate_${index}.jpg`;
    const outPath = path.join(outDir, outName);
    await plateCrop.writeAsync(outPath);
    
    console.log(`   📏 Plate size: ${pw}x${ph}px`);

    const plateText = await multiOCR(outPath);

    if (plateText && !csvSet.has(plateText)) {
      await appendCSV(plateText, plate.conf, outName);
      csvSet.add(plateText);
      console.log(`   💾 Saved to CSV\n`);
    } else if (!plateText) {
      console.log(`   ⚠️  No valid text detected\n`);
    } else {
      console.log(`   🔁 Duplicate (skipped)\n`);
    }

    index++;
  }
  
  console.log("🎉 Processing complete!");
  console.log(`📊 Total plates detected: ${index - 1}`);
  console.log(`💾 Unique plates saved: ${csvSet.size}`);
}

main().catch(console.error);
