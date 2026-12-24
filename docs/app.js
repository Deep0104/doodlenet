const pad = document.getElementById("pad");
const ctx = pad.getContext("2d");
const results = document.getElementById("results");
let strokes = [], drawing = false, session, classes;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

function drawStrokes(context, list, width) {
  context.strokeStyle = context.fillStyle = "#fff";
  context.lineWidth = width;
  context.lineCap = context.lineJoin = "round";
  for (const stroke of list) {
    context.beginPath();
    context.moveTo(...stroke[0]);
    for (const point of stroke) context.lineTo(...point);
    context.stroke();
  }
}

// Match the training data: crop to the drawing, centre it, shrink to 28x28.
function toInput() {
  const points = strokes.flat();
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const minX = Math.min(...xs), minY = Math.min(...ys);
  const w = Math.max(...xs) - minX, h = Math.max(...ys) - minY;
  const scale = 256 / Math.max(w, h, 1);
  const dx = (280 - w * scale) / 2, dy = (280 - h * scale) / 2;
  const big = document.createElement("canvas");
  big.width = big.height = 280;
  const context = big.getContext("2d", { willReadFrequently: true });
  drawStrokes(context, strokes.map(s => s.map(([x, y]) =>
    [(x - minX) * scale + dx, (y - minY) * scale + dy])), 16);
  const rgba = context.getImageData(0, 0, 280, 280).data;
  const out = new Float32Array(784);
  for (let y = 0; y < 280; y++)
    for (let x = 0; x < 280; x++)
      out[Math.floor(y / 10) * 28 + Math.floor(x / 10)] += rgba[(y * 280 + x) * 4 + 3] / 25500;
  return out;
}

function resultRow([name, p]) {
  const bar = `<div class="bar" style="width:${p * 100}%"></div>`;
  return `<div class="row"><b>${name}</b><div>${bar}</div><span>${Math.round(p * 100)}%</span></div>`;
}

async function predict() {
  if (!session || !strokes.length) return;
  const input = new ort.Tensor("float32", toInput(), [1, 1, 28, 28]);
  const logits = Array.from((await session.run({ image: input })).logits.data);
  const max = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - max));
  const total = exps.reduce((a, b) => a + b);
  const scores = exps.map((v, i) => [classes[i], v / total]);
  scores.sort((a, b) => b[1] - a[1]);
  results.innerHTML = scores.slice(0, 3).map(resultRow).join("");
}

function position(event) {
  const box = pad.getBoundingClientRect();
  return [(event.clientX - box.left) * pad.width / box.width, (event.clientY - box.top) * pad.height / box.height];
}

function redraw() {
  ctx.clearRect(0, 0, pad.width, pad.height);
  drawStrokes(ctx, strokes, 12);
}

pad.addEventListener("pointerdown", e => {
  pad.setPointerCapture(e.pointerId);
  drawing = true;
  strokes.push([position(e)]);
  redraw();
});
pad.addEventListener("pointermove", e => {
  if (!drawing) return;
  strokes[strokes.length - 1].push(position(e));
  redraw();
});
for (const name of ["pointerup", "pointercancel"])
  pad.addEventListener(name, () => { drawing = false; predict(); });
document.getElementById("clear").onclick = () => {
  strokes = [];
  redraw();
  results.textContent = "Draw something above.";
};

(async () => {
  try {
    const metrics = await (await fetch("metrics.json")).json();
    classes = metrics.classes;
    document.getElementById("classes").textContent = classes.join(", ");
    document.getElementById("card").innerHTML =
      `<p>Test accuracy <b>${(metrics.test_accuracy * 100).toFixed(1)}%</b> on ${metrics.test_images.toLocaleString()} unseen drawings. ` +
      `${metrics.train_images.toLocaleString()} training images, ${metrics.parameters.toLocaleString()} parameters.</p><table>` +
      Object.entries(metrics.per_class_accuracy).map(([c, a]) => `<tr><td>${c}</td><td>${(a * 100).toFixed(1)}%</td></tr>`).join("") +
      `</table><p>Data: <a href="https://github.com/googlecreativelab/quickdraw-dataset">Quick, Draw! by Google</a>, CC BY 4.0.</p>`;
    session = await ort.InferenceSession.create("model.onnx");
    results.textContent = "Draw something above.";
  } catch (error) {
    results.textContent = "Could not load the model: " + error.message;
  }
})();
