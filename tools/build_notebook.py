#!/usr/bin/env python3
"""Build notebooks/image_to_3d_t4.ipynb from the cells below.

The helper module depth3d.py is embedded verbatim in the notebook so the
notebook works standalone in Colab. Run this script after editing depth3d.py
or any cell:

    python tools/build_notebook.py          # write the notebook
    python tools/build_notebook.py --check  # exit 1 if the notebook is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "image_to_3d_t4.ipynb"
HELPERS = ROOT / "depth3d.py"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_cells() -> list[dict]:
    helpers = HELPERS.read_text(encoding="utf-8").rstrip() + "\n"

    return [
        md(
            """
# Image to 3D on Google Colab (Tesla T4)

Turn a single photo into a 3D point cloud (and an optional mesh) with a
monocular depth model:

| Step | Tool |
| --- | --- |
| Depth estimation | Depth Anything V2 Small via `transformers` |
| 3D reconstruction | pinhole unprojection with NumPy |
| Interactive view | Plotly `scatter3d` |
| Export | binary PLY point cloud, OBJ mesh with vertex colours |

**Runtime:** `Runtime -> Change runtime type -> T4 GPU`.

**What you get:** `scene.ply` (open it in MeshLab, Blender, CloudCompare or
Windows 3D Viewer) and optionally `scene.obj`.

**Reality check:** this is 2.5D, not a full 3D scan. One photo cannot see behind
objects, so the back side is missing, and the depth is relative, not metric.
"""
        ),
        code(
            """
import platform
import subprocess

import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name)
    print("VRAM:", round(props.total_memory / 1024**3, 1), "GB")
    print("Compute capability:", f"{props.major}.{props.minor}")
    print(
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
else:
    print("No GPU detected. In Colab: Runtime -> Change runtime type -> T4 GPU")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
"""
        ),
        code(
            """
# transformers + accelerate for the depth model. The rest is preinstalled on Colab.
%pip install -q "transformers>=4.45" accelerate

print("transformers installed.")
"""
        ),
        md(
            """
If the import in the next cell fails with `ModuleNotFoundError`, use
`Runtime -> Restart session` and then run the notebook from the top. The
install cell can be skipped on later runs.
"""
        ),
        code(
            """
import os
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("Running on:", torch.cuda.get_device_name(0))
"""
        ),
        md(
            """
## Load a depth model

`depth-anything/Depth-Anything-V2-Small-hf` is small (~25M parameters), fast on
a T4, and good enough for a first result. Other options:

| Model | Notes |
| --- | --- |
| `depth-anything/Depth-Anything-V2-Small-hf` | default, Apache-2.0, fastest |
| `depth-anything/Depth-Anything-V2-Base-hf` | sharper, slower, non-commercial license |
| `Intel/dpt-hybrid-midas` | alternative architecture, non-commercial license |

Check each model card for license terms before commercial use.
"""
        ),
        code(
            """
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device).eval()
print("Loaded", MODEL_ID)
"""
        ),
        md(
            """
## Helper functions

The next cell is `depth3d.py` from this repository, embedded so the notebook
works on its own in Colab. It contains the depth normalisation, unprojection,
PLY/OBJ writers and mesh builder, all in plain NumPy. The same file is
unit-tested in the repository (`python -m unittest discover -s tests -t .`).
"""
        ),
        code(
            "# --- depth3d.py (embedded; tools/build_notebook.py keeps this in sync) ---\n"
            + helpers
            + "# --- end depth3d.py ---"
        ),
        md(
            """
## Pick an image

Run the next cell and upload a photo. For a quick test without uploading, set
`USE_SAMPLE = True` to download the PyTorch demo dog image. Photos are
downscaled to `MAX_SIDE` pixels on the long side to keep plotting and export
fast.
"""
        ),
        code(
            """
USE_SAMPLE = False
SAMPLE_URL = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
MAX_SIDE = 1024

if USE_SAMPLE:
    IMAGE_PATH = "sample_dog.jpg"
    urllib.request.urlretrieve(SAMPLE_URL, IMAGE_PATH)
else:
    from google.colab import files

    uploaded = files.upload()
    IMAGE_PATH = next(iter(uploaded))

image = Image.open(IMAGE_PATH).convert("RGB")
if max(image.size) > MAX_SIDE:
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
print("Image:", IMAGE_PATH, "->", image.size)
"""
        ),
        md(
            """
## Estimate depth

The model outputs a low-resolution *relative* depth map: bigger values are
closer to the camera. It is resized to the original image size with bicubic
interpolation and scaled to [0, 1] for plotting and meshing.
"""
        ),
        code(
            """
inputs = processor(images=image, return_tensors="pt").to(device)

t0 = time.perf_counter()
with torch.no_grad():
    outputs = model(**inputs)
    predicted_depth = outputs.predicted_depth
if device.type == "cuda":
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0

depth = (
    torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=image.size[::-1],  # (height, width)
        mode="bicubic",
        align_corners=False,
    )
    .squeeze()
    .cpu()
    .numpy()
)

depth_norm = normalize_depth(depth)
print(f"Depth inferred in {elapsed:.2f}s")
print(f"Raw depth range: {float(depth.min()):.3f} .. {float(depth.max()):.3f}")
print("Normalised depth:", depth_norm.shape, "->", float(depth_norm.min()), "..", float(depth_norm.max()))
"""
        ),
        code(
            """
image_np = np.asarray(image)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(image_np)
axes[0].set_title("Input photo")
axes[0].axis("off")

im = axes[1].imshow(depth_norm, cmap="magma")
axes[1].set_title("Depth (brighter = closer)")
axes[1].axis("off")
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Point cloud

Each pixel `(u, v)` becomes a 3D point using a pinhole camera model. The field
of view is a guess (`FOV_DEG`); `SCENE_DEPTH` sets the depth of the farthest
pixel in arbitrary scene units. Neither is metric unless you calibrate them.

Drag to orbit and scroll to zoom in the interactive Plotly view below.
"""
        ),
        code(
            """
FOV_DEG = 60.0        # assumed horizontal field of view of the photo
SCENE_DEPTH = 2.0     # depth of the farthest pixel, in scene units
PLOT_STEP = 4         # plot every 4th pixel in each direction

points, colors = depth_to_points(
    depth_norm, image_np, fov_deg=FOV_DEG, scene_depth=SCENE_DEPTH
)
stats = point_cloud_stats(points)
print("Points:", stats["points"])
print("Bounding box size (x, y, z):", [round(value, 3) for value in stats["size"]])
"""
        ),
        code(
            """
import plotly.graph_objects as go

height, width = depth_norm.shape
sub_points = points.reshape(height, width, 3)[::PLOT_STEP, ::PLOT_STEP].reshape(-1, 3)
sub_colors = colors.reshape(height, width, 3)[::PLOT_STEP, ::PLOT_STEP].reshape(-1, 3)
rgb_strings = [
    f"rgb({r},{g},{b})"
    for r, g, b in np.clip(sub_colors * 255, 0, 255).astype(int)
]

fig = go.Figure(
    data=[
        go.Scatter3d(
            x=sub_points[:, 0],
            y=sub_points[:, 1],
            z=sub_points[:, 2],
            mode="markers",
            marker=dict(size=1.6, color=rgb_strings, opacity=0.95),
        )
    ]
)
fig.update_layout(
    scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, aspectmode="data"),
    margin=dict(l=0, r=0, t=0, b=0),
    height=600,
    title="Drag to orbit, scroll to zoom",
)
fig.show()
"""
        ),
        md(
            """
## Export

`scene.ply` is a binary little-endian point cloud with RGB colours. It opens in
MeshLab, Blender, CloudCompare and Windows 3D Viewer.
"""
        ),
        code(
            """
# Full-resolution point cloud. Use points[::2], colors[::2] for a smaller file.
count = write_ply("scene.ply", points, colors)
size_mb = os.path.getsize("scene.ply") / 1e6
print(f"Wrote scene.ply ({count} points, {size_mb:.1f} MB)")
"""
        ),
        md(
            """
### Optional: mesh (`scene.obj`)

The mesh is a regular grid over the image. Quads that straddle a depth jump
(more than `MAX_JUMP`) are dropped so object edges do not stretch into walls.
`MESH_STEP = 2` keeps the file size reasonable; use 1 for full resolution.
"""
        ),
        code(
            """
MESH_STEP = 2       # pixel step for the mesh
MAX_JUMP = 0.08     # skip quads whose corner depths differ by more than this

vertices, vertex_colors, faces = depth_to_mesh(
    depth_norm,
    image_np,
    step=MESH_STEP,
    fov_deg=FOV_DEG,
    scene_depth=SCENE_DEPTH,
    max_jump=MAX_JUMP,
)
face_count = write_obj("scene.obj", vertices, vertex_colors, faces)
print(f"Wrote scene.obj ({len(vertices)} vertices, {face_count} faces)")
"""
        ),
        md("## Save to Google Drive (optional)"),
        code(
            """
# from google.colab import drive
# import shutil
# drive.mount("/content/drive")
# for name in ("scene.ply", "scene.obj"):
#     shutil.copy(name, f"/content/drive/MyDrive/{name}")
# print("Copied scene.ply and scene.obj to My Drive")
"""
        ),
        md(
            """
## T4 tips and troubleshooting

**Performance**

- The Small model runs in well under a second on a T4 after the first call
  (which downloads the weights). The Base model is slower and heavier.
- Most of the time is spent in plotting and exporting, not inference.
- Keep `MAX_SIDE = 1024` or lower for big phone photos; a 4000 px photo makes
  the point cloud huge for no visual gain.
- `PLOT_STEP` only affects the interactive view. Export uses the full cloud
  unless you slice it yourself.

**Troubleshooting**

- `No GPU detected` -> Runtime -> Change runtime type -> T4 GPU, then
  Runtime -> Restart session.
- `ModuleNotFoundError: transformers` -> run the `%pip install` cell again,
  then Runtime -> Restart session, then run from the top.
- Upload prompt does not appear -> make sure the "Pick an image" cell ran and
  the browser allowed the file dialog.
- Colab disconnected -> files in `/content` are lost. Save exports to Drive
  with the optional cell, or re-run the notebook.
- Holes or stretched triangles at object borders -> lower `MAX_JUMP` (more
  culling) or raise `MESH_STEP`.

**Limitations**

- Depth is relative: the scene has no real-world scale. Two photos of the same
  object can produce clouds of different sizes.
- Occluded surfaces (the back of objects, the ground behind a table) are not
  reconstructed.
- Thin structures, reflective surfaces and transparent objects confuse the
  depth model.
- The point cloud has one point per pixel: it is a coloured surface, not a
  watertight solid. For 3D printing you would need to clean and close the mesh
  in a tool like Blender or MeshLab.
"""
        ),
    ]


def build_notebook() -> dict:
    return {
        "cells": build_cells(),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Colab notebook")
    parser.add_argument("--check", action="store_true", help="only check that the notebook is up to date")
    args = parser.parse_args()

    text = render()
    if args.check:
        if not NOTEBOOK.exists():
            print(f"{NOTEBOOK} is missing", file=sys.stderr)
            return 1
        if NOTEBOOK.read_text(encoding="utf-8") != text:
            print(f"{NOTEBOOK} is out of date; run python tools/build_notebook.py", file=sys.stderr)
            return 1
        print(f"{NOTEBOOK} is up to date")
        return 0

    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
