import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from vision_edge.app import create_app
from vision_edge.dataset import CLASSES, generate_tile


def _tile_png_bytes(class_name: str, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    hwc = generate_tile(CLASSES.index(class_name), rng)
    img = Image.fromarray((hwc * 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_flask_ui_health_classify_and_gradcam_explain() -> None:
    art_dir = Path(__file__).resolve().parents[1] / "artifacts"
    app = create_app(art_dir)
    client = app.test_client()

    ui = client.get("/")
    assert ui.status_code == 200
    assert b"Quantized Vision Edge Defect Inspection" in ui.data

    h = client.get("/health")
    assert h.status_code == 200
    assert h.get_json()["runtime"] == "onnxruntime-int8"

    for cls_name in CLASSES:
        png = _tile_png_bytes(cls_name, seed=42)
        res = client.post(
            "/classify",
            data={"file": (io.BytesIO(png), f"{cls_name.lower()}.png")},
            content_type="multipart/form-data",
        )
        assert res.status_code == 200
        body = res.get_json()
        assert body["predicted_class"] == cls_name
        assert body["confidence"] > 0.70

    # Verify Grad-CAM explanation endpoint returns a valid PNG overlay
    scratch_png = _tile_png_bytes("SCRATCH", seed=19)
    exp = client.post(
        "/explain",
        json={"image_base64": base64.b64encode(scratch_png).decode("ascii")},
    )
    assert exp.status_code == 200
    ebody = exp.get_json()
    assert ebody["predicted_class"] == "SCRATCH"
    decoded = base64.b64decode(ebody["gradcam_png_base64"])
    assert decoded[:8] == b"\x89PNG\r\n\x1a\n"


def test_missing_image_returns_400() -> None:
    art_dir = Path(__file__).resolve().parents[1] / "artifacts"
    app = create_app(art_dir)
    client = app.test_client()

    r1 = client.post("/classify", json={})
    assert r1.status_code == 400
    r2 = client.post("/explain", json={})
    assert r2.status_code == 400
