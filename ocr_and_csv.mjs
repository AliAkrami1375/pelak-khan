// ocr_and_csv.mjs
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import Tesseract from "tesseract.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const OUTPUT_DIR = path.join(__dirname, "output");
const CSV_PATH = path.join(__dirname, "plates.csv");

// تبدیل اعداد عربی/فارسی به انگلیسی برای یکدست شدن
function normalizeDigits(str) {
  const map = {
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
  };
  return str.replace(/[۰-۹٠-٩]/g, (d) => map[d] || d);
}

// تمیز کردن خروجی OCR برای پلاک
function cleanPlateText(raw) {
  if (!raw) return "";
  let text = raw
    .replace(/\s+/g, "")       // همه فاصله‌ها حذف
    .replace(/[^\u0600-\u06FF0-9A-Za-z]/g, ""); // فقط فارسی + عدد + حروف لاتین

  text = normalizeDigits(text);
  return text;
}

async function ocrPlate(imagePath) {
  console.log("🔎 OCR on:", imagePath);

  const { data } = await Tesseract.recognize(
    imagePath,
    "fas+eng",
    {
      tessedit_char_whitelist:
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZابپتثجچحخدذرزسشصضطظعغفقکگلمنوهی",
      logger: (m) => {
        if (m.status === "recognizing text") {
          process.stdout.write(`\r📖 OCR progress: ${(m.progress * 100).toFixed(0)}%`);
        }
      },
    }
  );

  console.log("\n📤 Raw OCR:", JSON.stringify(data.text));
  const plate = cleanPlateText(data.text);
  console.log("✅ Cleaned plate:", plate || "(empty)");

  return plate;
}

function loadExistingPlates() {
  if (!fs.existsSync(CSV_PATH)) return new Set();

  const content = fs.readFileSync(CSV_PATH, "utf-8");
  const lines = content.split(/\r?\n/).filter((l) => l.trim().length > 0);

  const plates = new Set();
  for (const line of lines) {
    const parts = line.split(",");
    if (parts[0]) {
      plates.add(parts[0].trim());
    }
  }
  return plates;
}

function appendPlateToCSV(plate, imageFileName) {
  const existed = fs.existsSync(CSV_PATH);
  const header = "plate,image\n";

  if (!existed) {
    fs.writeFileSync(CSV_PATH, header);
  }

  const line = `${plate},${imageFileName}\n`;
  fs.appendFileSync(CSV_PATH, line);

  console.log("📝 Added to CSV:", line.trim());
}

async function main() {
  // پیدا کردن همه فایل‌هایی که شبیه plate_exact_X.jpg هستند
  const files = fs.readdirSync(OUTPUT_DIR)
    .filter((f) => f.startsWith("plate_exact_") && f.toLowerCase().endsWith(".jpg"));

  if (files.length === 0) {
    console.log("⛔ No plate_exact_*.jpg found in", OUTPUT_DIR);
    return;
  }

  console.log("📂 Found plate crops:", files);

  const existing = loadExistingPlates();
  console.log("📚 Existing plates in CSV:", existing);

  for (const file of files) {
    const fullPath = path.join(OUTPUT_DIR, file);
    try {
      const plate = await ocrPlate(fullPath);
      if (!plate) {
        console.log("⚠️ Empty OCR result, skip.");
        continue;
      }

      if (existing.has(plate)) {
        console.log("🔁 Plate already in CSV, skip:", plate);
        continue;
      }

      appendPlateToCSV(plate, file);
      existing.add(plate);
    } catch (err) {
      console.error("❌ OCR error for", file, err);
    }
  }

  console.log("🎉 OCR + CSV done.");
}

main().catch((e) => console.error("Fatal:", e));
