# Quantized Vision Edge Defect Inspection Microservice

CPU-optimized industrial surface defect inspection microservice combining **Computer Vision**, **PyTorch** CNN training + **Grad-CAM** visual explainability, **TensorFlow / Keras** parity & TFLite INT8 export module, **ONNX FP32** and **static INT8 (QDQ)** quantization via `onnxruntime.quantization`, and a **Flask** REST API + drag-and-drop inspection web UI.

## Architecture

```mermaid
flowchart LR
    Data["Procedural Inspection Tiles<br/>(OK / SCRATCH / STAIN / DENT)"] --> Train["PyTorch EdgeInspectionCNN<br/>(or TF/Keras Parity)"]
    Train -->|defect_cnn.pt| GradCAM["Grad-CAM Saliency<br/>(POST /explain)"]
    Train -->|torch.onnx.export| FP32["ONNX FP32<br/>(247.42 KB)"]
    FP32 -->|Static QDQ Calibration| INT8["ONNX INT8<br/>(72.69 KB, -70.6%)"]
    INT8 --> Flask["Flask REST API + Upload UI<br/>(/, /health, /classify, /explain)"]
    GradCAM --> Flask
```

## Measured Benchmarks (Local CPU — Python 3.12, `torch 2.16.0+cpu`, `onnxruntime 1.32.0`)

Reproduced directly via `.venv/bin/python scripts/train_and_quantize.py --output-dir artifacts` (880 training tiles, 240 held-out test tiles across 4 classes: `OK`, `SCRATCH`, `STAIN`, `DENT`, single-image CPU inference after 10 warmup iterations):

| Runtime / Format | Test Accuracy | Macro F1 | p50 Latency | p95 Latency | p99 Latency | Model Size |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 (`defect_cnn.pt`) | 100.0% | 1.0000 | 0.8898 ms | 1.1251 ms | 1.1998 ms | 256.36 KB |
| ONNX Runtime FP32 (`defect_cnn_fp32.onnx`) | 100.0% | 1.0000 | **0.1546 ms** | **0.1784 ms** (6.31× vs PyTorch) | 0.1965 ms | 247.42 KB |
| ONNX Runtime INT8 QDQ (`defect_cnn_int8.onnx`) | **100.0%** | **1.0000** | 0.1889 ms | **0.2162 ms** (**5.20×** vs PyTorch) | 0.2346 ms | **72.69 KB** (**-70.62%** vs FP32) |

> On small 64×64 CNNs on x86 CPU without AVX-512 VNNI, QDQ quantize/dequantize nodes add minor overhead vs ONNX FP32 while delivering **70.62% artifact compression** (247.42 KB → 72.69 KB) and **5.20× lower p95 latency** than eager PyTorch with **zero accuracy loss**.

## Project Structure

- `src/vision_edge/dataset.py` — Reproducible 64×64 brushed-metal synthetic defect generator (`OK`, `SCRATCH`, `STAIN`, `DENT`) and PIL preprocessing.
- `src/vision_edge/model_pytorch.py` — `EdgeInspectionCNN` compact PyTorch architecture with named `last_conv` layer for Grad-CAM hooks.
- `src/vision_edge/model_tf.py` — Side-by-side TensorFlow / Keras equivalent CNN and TFLite INT8 post-training quantization helper (`pip install -e ".[tf]"`).
- `src/vision_edge/gradcam.py` — Forward/backward hook Grad-CAM saliency computation returning base64 PNG overlays blended onto the inspected image.
- `src/vision_edge/app.py` — Flask microservice (`GET /`, `GET /health`, `POST /classify`, `POST /explain`) serving ONNX Runtime INT8 classification + live Grad-CAM UI.
- `scripts/train_and_quantize.py` — Trains model, exports ONNX FP32, runs calibrated static INT8 quantization, and writes `artifacts/metadata.json`.
- `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` — Containerized Gunicorn deployment and automated CI.

## Quickstart

```bash
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Train PyTorch CNN, export ONNX FP32 + static INT8, and benchmark
.venv/bin/python scripts/train_and_quantize.py --output-dir artifacts

# 2. Run Flask API + Grad-CAM tests
.venv/bin/pytest -v

# 3. Launch local inspection microservice & web UI (http://localhost:5000)
.venv/bin/flask --app vision_edge.app run --port 5000
```
