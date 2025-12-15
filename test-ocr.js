import ort from "onnxruntime-node";

async function run() {
  const session = await ort.InferenceSession.create("./ocr/rec.onnx");

  console.log("INPUTS:", session.inputNames);
  console.log("OUTPUTS:", session.outputNames);

  const i = session.inputNames[0];
  const o = session.outputNames[0];

  // هیچ ورودی نمی‌دیم، فقط شکل ورودی/خروجی رو می‌گیریم
  const input = session.inputNames[0];
  console.log("Model input metadata:", session.inputMetadata[input]);
  console.log("Model output metadata:", session.outputMetadata[o]);
}

run();
