from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from flask import Flask, Response, jsonify, request
from PIL import Image

from vision_edge.dataset import CLASSES, preprocess_pil_image
from vision_edge.gradcam import compute_gradcam_overlay
from vision_edge.model_pytorch import EdgeInspectionCNN

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Vision Edge Defect Inspection</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px; margin: 32px auto; padding: 0 16px; color: #0f172a; }
    .drop { border: 2px dashed #94a3b8; border-radius: 12px; padding: 28px; text-align: center; background: #f8fafc; }
    button { background: #2563eb; color: #fff; border: 0; padding: 10px 16px; border-radius: 8px; cursor: pointer; margin-top: 12px; }
    .row { display: flex; gap: 20px; margin-top: 20px; align-items: flex-start; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow-x: auto; flex: 1; }
    img { border-radius: 8px; border: 1px solid #cbd5e1; }
  </style>
</head>
<body>
  <h1>Quantized Vision Edge Defect Inspection</h1>
  <p>Upload a surface tile image to classify with <strong>ONNX Runtime INT8</strong> and inspect <strong>Grad-CAM</strong> saliency.</p>
  <div class="drop">
    <input id="fileInput" type="file" accept="image/*" />
    <br />
    <button onclick="runInspect()">Classify &amp; Explain</button>
  </div>
  <div class="row">
    <img id="heatmap" width="192" height="192" alt="Grad-CAM Overlay" style="display:none" />
    <pre id="out">Waiting for image...</pre>
  </div>
  <script>
    async function runInspect() {
      const f = document.getElementById('fileInput').files[0];
      if (!f) { alert('Choose an image first'); return; }
      const fd = new FormData();
      fd.append('file', f);
      const [cRes, eRes] = await Promise.all([
        fetch('/classify', { method: 'POST', body: fd }),
        fetch('/explain', { method: 'POST', body: fd })
      ]);
      const cJson = await cRes.json();
      const eJson = await eRes.json();
      document.getElementById('out').textContent = JSON.stringify({ classify: cJson, explain_label: eJson.predicted_class }, null, 2);
      if (eJson.gradcam_png_base64) {
        const img = document.getElementById('heatmap');
        img.src = 'data:image/png;base64,' + eJson.gradcam_png_base64;
        img.style.display = 'block';
      }
    }
  </script>
</body>
</html>
"""


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _load_image_from_request() -> Image.Image:
    if "file" in request.files:
        return Image.open(request.files["file"].stream)
    payload = request.get_json(silent=True) or {}
    if "image_base64" in payload:
        raw = base64.b64decode(payload["image_base64"])
        return Image.open(io.BytesIO(raw))
    raise ValueError("Provide multipart form field 'file' or JSON field 'image_base64'.")


def create_app(artifact_dir: Path | None = None) -> Flask:
    art_dir = artifact_dir or Path(os.getenv("VISION_ARTIFACT_DIR", str(Path(__file__).resolve().parents[2] / "artifacts")))
    int8_path = art_dir / "defect_cnn_int8.onnx"
    fp32_path = art_dir / "defect_cnn_fp32.onnx"
    pt_path = art_dir / "defect_cnn.pt"
    meta_path = art_dir / "metadata.json"

    onnx_path = int8_path if int8_path.exists() else fp32_path
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found in {art_dir}. Run scripts/train_and_quantize.py first.")

    runtime_label = "onnxruntime-int8" if onnx_path == int8_path else "onnxruntime-fp32"
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    pt_model = EdgeInspectionCNN(num_classes=len(CLASSES))
    if pt_path.exists():
        pt_model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    pt_model.eval()

    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        return Response(INDEX_HTML, mimetype="text/html")

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "runtime": runtime_label,
                "classes": list(CLASSES),
                "benchmarks": metadata.get("benchmarks", {}),
            }
        )

    @app.post("/classify")
    def classify():
        try:
            img = _load_image_from_request()
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        arr = preprocess_pil_image(img)
        t0 = time.perf_counter()
        logits = session.run(None, {input_name: arr})[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        return jsonify(
            {
                "predicted_class": CLASSES[idx],
                "confidence": round(float(probs[idx]), 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
                "runtime": runtime_label,
                "latency_ms": round(latency_ms, 4),
            }
        )

    @app.post("/explain")
    def explain():
        try:
            img = _load_image_from_request()
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        arr = preprocess_pil_image(img)
        t0 = time.perf_counter()
        idx, probs, b64_png = compute_gradcam_overlay(pt_model, arr)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return jsonify(
            {
                "predicted_class": CLASSES[idx],
                "confidence": round(float(probs[idx]), 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
                "latency_ms": round(latency_ms, 4),
                "gradcam_png_base64": b64_png,
            }
        )

    return app


def _lazy_app() -> Flask:
    art_dir = Path(os.getenv("VISION_ARTIFACT_DIR", str(Path(__file__).resolve().parents[2] / "artifacts")))
    if (art_dir / "defect_cnn_int8.onnx").exists() or (art_dir / "defect_cnn_fp32.onnx").exists():
        return create_app(art_dir)
    return Flask(__name__)


app = _lazy_app()
