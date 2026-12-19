from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image

from vision_edge.dataset import IMAGE_SIZE
from vision_edge.model_pytorch import EdgeInspectionCNN


def compute_gradcam_overlay(model: EdgeInspectionCNN, input_nchw: np.ndarray, class_idx: int | None = None) -> tuple[int, np.ndarray, str]:
    """Compute Grad-CAM saliency map from `model.last_conv` and return (pred_idx, probs, base64_png)."""
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = model.last_conv.register_forward_hook(fwd_hook)
    h2 = model.last_conv.register_full_backward_hook(bwd_hook)
    try:
        x = torch.from_numpy(input_nchw.astype(np.float32)).requires_grad_(True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        target_idx = int(np.argmax(probs)) if class_idx is None else int(class_idx)

        model.zero_grad()
        logits[0, target_idx].backward()

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]  # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
    finally:
        h1.remove()
        h2.remove()

    # Resize heatmap to input image resolution and blend with original RGB image
    cam_img = Image.fromarray((cam * 255).astype(np.uint8), mode="L").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    cam_arr = np.asarray(cam_img, dtype=np.float32) / 255.0

    # Simple jet-like RGB colormap (blue -> green -> yellow -> red)
    heat = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    heat[:, :, 0] = np.clip(1.5 * cam_arr, 0.0, 1.0)
    heat[:, :, 1] = np.clip(1.5 - np.abs(2.0 * cam_arr - 1.0) * 1.5, 0.0, 1.0) * cam_arr
    heat[:, :, 2] = np.clip(1.0 - 1.5 * cam_arr, 0.0, 1.0)

    orig_hwc = np.transpose(input_nchw[0], (1, 2, 0))
    blended = np.clip(0.58 * orig_hwc + 0.42 * heat, 0.0, 1.0)
    out_img = Image.fromarray((blended * 255).astype(np.uint8), mode="RGB").resize(
        (192, 192), Image.Resampling.NEAREST
    )

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return target_idx, probs, b64
