import { createWorker } from 'tesseract.js';
import path from 'path';
import { fileURLToPath } from 'url';
import Jimp from 'jimp';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

(async () => {
  // پیش‌پردازش تصویر
  const img = await Jimp.read('./output/s.jpg');
  
  img
    .grayscale()
    .contrast(0.8)
    .brightness(0.1);
  
  // ذخیره موقت
  const tempPath = './output/plate_1_processed.jpg';
  await img.writeAsync(tempPath);
  
  const worker = await createWorker('fas+eng', 1, {
    langPath: __dirname,
  });
  
  await worker.setParameters({
    tessedit_char_whitelist: '۰۱۲۳۴۵۶۷۸۹0123456789ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی',
    tessedit_pageseg_mode: '7',
    tessedit_ocr_engine_mode: '1',
  });
  
  const ret = await worker.recognize(tempPath);
  console.log('نتیجه:', ret.data.text);
  console.log('اعتماد:', ret.data.confidence);
  await worker.terminate();
})();