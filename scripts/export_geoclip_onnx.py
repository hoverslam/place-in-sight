"""Export GeoCLIP to the files `GeoCLIPOnnx` reads (needs torch and geoclip).

    uv run scripts/export_geoclip_onnx.py [out_dir]   # default: artifacts/geoclip-onnx

Writes:
    image_encoder.onnx(.data)   CLIP image encoder + GeoCLIP projection, 8-bit weights
    gallery.npz                 gallery coordinates, 8-bit location embeddings, logit scale

The encoder's weights are stored 8-bit and unpacked on the fly (weight-only quantization);
the math itself stays float32. Quantizing activations as well, or using 4-bit weights,
changes the top guess on a noticeable share of photos (see scripts/compare_models.py).
The weights go in a separate .data file, which onnxruntime memory-maps instead of copying.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from geoclip import GeoCLIP
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from torch import nn
from torch.nn.functional import normalize

DEFAULT_OUT = Path(__file__).parent.parent / "artifacts" / "geoclip-onnx"
ENCODER = "image_encoder.onnx"


class ImageEmbedder(nn.Module):
    """Preprocessed photo -> unit-length 512-d embedding, as GeoCLIP computes it."""

    def __init__(self, model: GeoCLIP) -> None:
        super().__init__()
        clip = model.image_encoder.CLIP
        self.vision = clip.vision_model
        self.projection = clip.visual_projection
        self.mlp = model.image_encoder.mlp

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pooled = self.vision(pixel_values=pixel_values).pooler_output
        return normalize(self.mlp(self.projection(pooled)), dim=1)


def export_gallery(model: GeoCLIP, path: Path) -> None:
    with torch.no_grad():
        locations = normalize(model.location_encoder(model.gps_gallery), dim=1).numpy()
    scales = (np.abs(locations).max(axis=1) / 127).astype(np.float32)
    np.savez(
        path,
        coords=model.gps_gallery.numpy().astype(np.float32),
        embeddings=np.round(locations / scales[:, None]).astype(np.int8),
        scales=scales,
        logit_scale=np.float32(model.logit_scale.exp().item()),
    )


def export_encoder(model: GeoCLIP, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "fp32.onnx"
        torch.onnx.export(
            ImageEmbedder(model).eval(),
            (torch.zeros(1, 3, 224, 224),),
            full,
            input_names=["pixel_values"],
            output_names=["image_embedding"],
            dynamo=True,
            external_data=False,
        )
        quantizer = MatMulNBitsQuantizer(onnx.load(full), bits=8, block_size=128, is_symmetric=True)
        quantizer.process()
    for stale in (out / ENCODER, out / f"{ENCODER}.data"):
        stale.unlink(missing_ok=True)  # onnx.save appends to an existing .data file
    onnx.save(
        quantizer.model.model,
        out / ENCODER,
        save_as_external_data=True,
        location=f"{ENCODER}.data",
    )


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    model = GeoCLIP().eval()
    export_gallery(model, out / "gallery.npz")
    print(f"wrote {out / 'gallery.npz'}")
    export_encoder(model, out)
    print(f"wrote {out / ENCODER} and {out / ENCODER}.data")


if __name__ == "__main__":
    main()
