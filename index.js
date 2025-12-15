import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import ort from "onnxruntime-node";
import Jimp from "jimp";
import Tesseract from "tesseract.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ---- مدل‌ها ----
const VEHICLE_MODEL_PATH = path.join(__dirname, "yolov8n.onnx");
// ⬇️ اینجا مدل جدید پلاک
const PLATE_MODEL_PATH = path.join(__dirname, "license-plate-finetune-v1n.onnx");

const CSV_PATH = path.join(__dirname, "plates.csv");
const TESSDATA_PATH = __dirname; // مسیر فایل‌های traineddata

// ورودی YOLO ماشین ثابت ۶۴۰ است
const VEHICLE_INPUT_SIZE = 640;

// ورودی مدل پلاک را بعد از لود، از متادیتا می‌خوانیم
let PLATE_INPUT_SIZE = 640; // مقدار پیش‌فرض، بعداً اوررایت می‌شود

const VEHICLE_CLASS_IDS = [2, 3, 5, 7];
const CONF_THRESH = 0.25;

// -------------------------
//  توابع کمکی پلاک / OCR
// -------------------------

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

const PLATE_REGEXES = [
  /^[0-9]{2}[\u0600-\u06FF][0-9]{3}[0-9]{2}$/, // مثل: 45الف44467
  /^[0-9]{2}[\u0600-\u06FF][0-9]{3}$/,        // بدون کد شهر
];

function isValidPlate(text) {
  if (!text) return false;
  if (text.length < 5 || text.length > 12) return false;

  const digitCount = (text.match(/[0-9]/g) || []).length;
  const persianCount = (text.match(/[\u0600-\u06FF]/g) || []).length;

  if (digitCount < 2) return false;
  if (persianCount === 0 && text.length < 6) return false;

  if (PLATE_REGEXES.some((r) => r.test(text))) return true;

  return true;
}

function scorePlate(text) {
  const digitCount = (text.match(/[0-9]/g) || []).length;
  const persianCount = (text.match(/[\u0600-\u06FF]/g) || []).length;
  let score = 0;
  score += digitCount * 1.5 + persianCount * 2;
  if (PLATE_REGEXES.some((r) => r.test(text))) score += 10;
  if (text.length < 6 || text.length > 9) score -= 3;
  return score;
}

function cleanPlateText(text) {
  if (!text) return "";
  text = text.replace(/\s+/g, "");
  text = normalizePersianDigits(text);
  text = text.replace(/ایران/g, "");
  text = text.replace(/[^\u0600-\u06FF0-9A-Za-z]/g, "");
  return text;
}

// --------------------
//  OCR با Tesseract
// --------------------

async function ocrWithTesseract(imagePath, config = {}) {
  let tempPath = null;
  try {
    const img = await Jimp.read(imagePath);

    const minHeight = config.minHeight || 200;
    if (img.bitmap.height < minHeight) {
      const scale = minHeight / img.bitmap.height;
      img.scale(scale, Jimp.RESIZE_BICUBIC);
    }

    img
      .greyscale()
      .normalize()
      .contrast(0.6)
      .brightness(0.05);

    img.blur(1);

    let sum = 0;
    let count = 0;
    img.scan(0, 0, img.bitmap.width, img.bitmap.height, function (x, y, idx) {
      const gray = this.bitmap.data[idx];
      sum += gray;
      count++;
    });

    const mean = sum / count;
    const threshold = config.threshold || mean - 10;

    let blackCount = 0;
    let whiteCount = 0;

    img.scan(0, 0, img.bitmap.width, img.bitmap.height, function (x, y, idx) {
      const gray = this.bitmap.data[idx];
      const v = gray > threshold ? 255 : 0;
      this.bitmap.data[idx] = v;
      this.bitmap.data[idx + 1] = v;
      this.bitmap.data[idx + 2] = v;
      if (v === 0) blackCount++;
      else whiteCount++;
    });

    if (blackCount > whiteCount) {
      img.invert();
    }

    img.convolute([
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ]);

    tempPath = imagePath.replace(/(\.\w+)?$/, `_ocr_${Date.now()}.jpg`);
    await img.writeAsync(tempPath);

    const { data } = await Tesseract.recognize(tempPath, "fas+eng", {
      langPath: TESSDATA_PATH,
      tessedit_char_whitelist:
        "۰۱۲۳۴۵۶۷۸۹0123456789ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیABCDEFGHIJKLMNOPQRSTUVWXYZ",
      tessedit_pageseg_mode: config.psm || 7,
      user_defined_dpi: "300",
      tessedit_ocr_engine_mode: 1,
      preserve_interword_spaces: "0",
      logger: () => {},
    });

    if (tempPath && fs.existsSync(tempPath)) fs.unlinkSync(tempPath);

    return cleanPlateText(data.text);
  } catch (err) {
    if (tempPath && fs.existsSync(tempPath)) {
      try {
        fs.unlinkSync(tempPath);
      } catch {}
    }
    return "";
  }
}

async function multiOCR(imagePath) {
  console.log(`      🔍 Running Tesseract OCR with multiple configs...`);

  const [t1, t2, t3, t4, t5, t6] = await Promise.all([
    ocrWithTesseract(imagePath, { minHeight: 150, psm: 7, threshold: 120 }),
    ocrWithTesseract(imagePath, { minHeight: 200, psm: 7, threshold: 110 }),
    ocrWithTesseract(imagePath, { minHeight: 250, psm: 7, threshold: 100 }),
    ocrWithTesseract(imagePath, { minHeight: 180, psm: 6, threshold: 120 }),
    ocrWithTesseract(imagePath, { minHeight: 200, psm: 8, threshold: 115 }),
    ocrWithTesseract(imagePath, { minHeight: 220, psm: 13, threshold: 110 }),
  ]);

  const results = [
    { method: "150px-psm7-t120", text: t1 },
    { method: "200px-psm7-t110", text: t2 },
    { method: "250px-psm7-t100", text: t3 },
    { method: "180px-psm6-t120", text: t4 },
    { method: "200px-psm8-t115", text: t5 },
    { method: "220px-psm13-t110", text: t6 },
  ];

  const validResults = results.filter((r) => isValidPlate(r.text));

  console.log(`      📊 Results:`);
  results.forEach((r) => {
    const valid = isValidPlate(r.text) ? "✓" : "✗";
    console.log(`         ${valid} ${r.method}: "${r.text}"`);
  });

  if (validResults.length === 0) return "";

  const scored = validResults.map((r) => ({
    ...r,
    score: scorePlate(r.text),
  }));

  const best = scored.sort((a, b) => b.score - a.score)[0];
  console.log(
    `      ✅ Selected: "${best.text}" (${best.method}, score: ${best.score.toFixed(
      1
    )})`
  );

  return best.text;
}

// -------------------
//  YOLO helpers
// -------------------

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

async function loadImageToTensor(imagePath, size) {
  const img = await Jimp.read(imagePath);
  return { tensor: imageToTensor(img, size), img };
}

function xywh2xyxy(cx, cy, w, h) {
  return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
}

function scaleBack(x1, y1, x2, y2, imgW, imgH, modelSize) {
  const sx = imgW / modelSize;
  const sy = imgH / modelSize;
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
  const ax = (a.x1 + a.x2) / 2,
    ay = (a.y1 + a.y2) / 2;
  const bx = (b.x1 + b.x2) / 2,
    by = (b.y1 + b.y2) / 2;
  return Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2);
}

function strongNMS(dets, iouT = 0.45, cT = 40) {
  const sorted = [...dets].sort((a, b) => b.conf - a.conf);
  const final = [];
  while (sorted.length) {
    const best = sorted.shift();
    final.push(best);
    for (let i = sorted.length - 1; i >= 0; i--) {
      if (
        sorted[i].cls === best.cls &&
        (boxIoU(best, sorted[i]) > iouT ||
          centerDist(best, sorted[i]) < cT)
      ) {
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
    let bestScore = 0,
      bestCls = -1;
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
  // از متغیر PLATE_INPUT_SIZE که از متادیتا آمده استفاده می‌کنیم
  const tensor = imageToTensor(cropImg, PLATE_INPUT_SIZE);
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
  const [x1, y1, x2, y2] = scaleBack(
    best.x1n,
    best.y1n,
    best.x2n,
    best.y2n,
    cropImg.bitmap.width,
    cropImg.bitmap.height,
    PLATE_INPUT_SIZE
  );
  return { x1, y1, x2, y2, conf: best.conf };
}

// -------------------
//  CSV helpers
// -------------------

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
  const line = `${plate},${new Date().toISOString()},${conf.toFixed(
    4
  )},${image}\n`;
  if (!exists) {
    await fs.promises.writeFile(
      CSV_PATH,
      "plate,timestamp,confidence,image\n" + line
    );
  } else {
    await fs.promises.appendFile(CSV_PATH, line);
  }
}

// --------------
//  MAIN
// --------------

async function main() {
  const [, , inputPathArg, outDirArg] = process.argv;
  if (!inputPathArg) {
    console.log("Usage: node index.js <input_image> [output_dir]");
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

  console.log("🚗 Loading YOLO models...");
  const sessionV = await ort.InferenceSession.create(VEHICLE_MODEL_PATH);
  const sessionP = await ort.InferenceSession.create(PLATE_MODEL_PATH);

  // 👇 اینجا سایز ورودی مدل پلاک را از متادیتا می‌خوانیم
  const plateInputName = sessionP.inputNames[0];
  const plateMeta = sessionP.inputMetadata[plateInputName];
  if (
    plateMeta &&
    Array.isArray(plateMeta.dimensions) &&
    plateMeta.dimensions.length >= 4
  ) {
    // [batch, channels, height, width]
    PLATE_INPUT_SIZE = plateMeta.dimensions[2] || PLATE_INPUT_SIZE;
    console.log(`📐 Plate model input size detected: ${PLATE_INPUT_SIZE}`);
  } else {
    console.log(
      `⚠️ Could not detect plate input size from metadata, using default: ${PLATE_INPUT_SIZE}`
    );
  }

  console.log("📸 Processing:", path.basename(inputPath));
  const { tensor, img } = await loadImageToTensor(inputPath, VEHICLE_INPUT_SIZE);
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
    console.log(
      `🚙 Vehicle ${index}/${dets.length} (conf: ${(d.conf * 100).toFixed(1)}%)`
    );

    let [vx1, vy1, vx2, vy2] = scaleBack(
      d.x1,
      d.y1,
      d.x2,
      d.y2,
      img.bitmap.width,
      img.bitmap.height,
      VEHICLE_INPUT_SIZE
    );
    vx1 = Math.max(0, Math.round(vx1));
    vy1 = Math.max(0, Math.round(vy1));
    vx2 = Math.min(img.bitmap.width - 1, Math.round(vx2));
    vy2 = Math.min(img.bitmap.height - 1, Math.round(vy2));

    const vehicleCrop = img.clone().crop(vx1, vy1, vx2 - vx1, vy2 - vy1);

    const plate = await detectPlate(vehicleCrop, sessionP);
    if (!plate) {
      console.log(`   ❌ No plate detected\n`);
      index++;
      continue;
    }

    console.log(
      `   ✓ Plate found (conf: ${(plate.conf * 100).toFixed(1)}%)`
    );

    const paddingX = Math.round((plate.x2 - plate.x1) * 0.15);
    const paddingY = Math.round((plate.y2 - plate.y1) * 0.25);

    const px1 = Math.max(0, Math.round(vx1 + plate.x1 - paddingX));
    const py1 = Math.max(0, Math.round(vy1 + plate.y1 - paddingY));
    const px2 = Math.min(
      img.bitmap.width - 1,
      Math.round(vx1 + plate.x2 + paddingX)
    );
    const py2 = Math.min(
      img.bitmap.height - 1,
      Math.round(vy1 + plate.y2 + paddingY)
    );

    const pw = px2 - px1;
    const ph = py2 - py1;
    if (pw <= 0 || ph <= 0) {
      index++;
      continue;
    }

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
