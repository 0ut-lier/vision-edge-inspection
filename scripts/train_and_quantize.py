#!/usr/bin/env python3
"""Train EdgeInspectionCNN in PyTorch, export ONNX FP32 + INT8 quantized models, and benchmark on CPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from vision_edge.dataset import CLASSES, IMAGE_SIZE, generate_dataset
from vision_edge.model_pytorch import EdgeInspectionCNN


class TileCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, calib_images: np.ndarray) -> None:
        self.input_name = input_name
        self._iter = iter([{self.input_name: calib_images[i : i + 1]} for i in range(len(calib_images))])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def benchmark_onnx(onnx_path: Path, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    preds = []
    lat_ms = []
    # Warmup
    for i in range(10):
        sess.run(None, {in_name: X_test[i : i + 1]})
    for i in range(len(X_test)):
        sample = X_test[i : i + 1]
        t0 = time.perf_counter()
        logits = sess.run(None, {in_name: sample})[0][0]
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(int(np.argmax(logits)))

    p50, p95, p99 = [round(float(v), 4) for v in np.percentile(lat_ms, [50, 95, 99])]
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
    }


def benchmark_pytorch(model: EdgeInspectionCNN, X_test: np.ndarray, y_test: np.ndarray, pt_path: Path) -> dict[str, float]:
    model.eval()
    preds = []
    lat_ms = []
    with torch.no_grad():
        for i in range(10):
            model(torch.from_numpy(X_test[i : i + 1]))
        for i in range(len(X_test)):
            t_in = torch.from_numpy(X_test[i : i + 1])
            t0 = time.perf_counter()
            logits = model(t_in)[0].numpy()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append(int(np.argmax(logits)))

    p50, p95, p99 = [round(float(v), 4) for v in np.percentile(lat_ms, [50, 95, 99])]
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "size_kb": round(pt_path.stat().st_size / 1024.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--samples-per-class", type=int, default=220)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = generate_dataset(samples_per_class=args.samples_per_class, seed=42)
    X_test, y_test = generate_dataset(samples_per_class=60, seed=99)

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=32, shuffle=True)
    model = EdgeInspectionCNN(num_classes=len(CLASSES))
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(args.epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    pt_path = args.output_dir / "defect_cnn.pt"
    torch.save(model.state_dict(), pt_path)

    # Export ONNX FP32
    fp32_path = args.output_dir / "defect_cnn_fp32.onnx"
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Static INT8 QDQ quantization with calibration reader
    int8_path = args.output_dir / "defect_cnn_int8.onnx"
    reader = TileCalibrationReader("image", X_train[:120])
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    pt_bench = benchmark_pytorch(model, X_test, y_test, pt_path)
    fp32_bench = benchmark_onnx(fp32_path, X_test, y_test)
    int8_bench = benchmark_onnx(int8_path, X_test, y_test)

    report = {
        "classes": list(CLASSES),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "benchmarks": {
            "pytorch_fp32": pt_bench,
            "onnx_fp32": fp32_bench,
            "onnx_int8": int8_bench,
            "int8_vs_pytorch_p95_speedup_x": round(pt_bench["p95_ms"] / max(1e-6, int8_bench["p95_ms"]), 2),
            "int8_vs_fp32_size_reduction_pct": round(
                (1.0 - int8_bench["size_kb"] / max(1e-6, fp32_bench["size_kb"])) * 100.0, 2
            ),
        },
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
