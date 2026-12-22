# image-to-3d-colab

Turn a single photo into a 3D point cloud (and an optional mesh) in Google
Colab on a **Tesla T4**.

| Step | Tool |
| --- | --- |
| Depth estimation | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) via `transformers` |
| 3D reconstruction | pinhole unprojection with NumPy |
| Interactive view | Plotly `scatter3d` |
| Export | binary PLY point cloud, OBJ mesh with per-vertex colour |

## Open in Colab

1. Push this repository to GitHub.
2. Open `notebooks/image_to_3d_t4.ipynb` in Colab. Direct link once pushed:

   ```text
   https://colab.research.google.com/github/<your-username>/image-to-3d-colab/blob/main/notebooks/image_to_3d_t4.ipynb
   ```

3. In Colab choose **Runtime -> Change runtime type -> T4 GPU**.
4. Run the cells from top to bottom. Upload a photo when prompted, or set
   `USE_SAMPLE = True` to use the PyTorch demo dog image.

## What the notebook does

1. Checks the GPU.
2. Installs `transformers` and `accelerate`.
3. Loads `depth-anything/Depth-Anything-V2-Small-hf`.
4. Lets you upload a photo (downscaled to `MAX_SIDE` on the long side).
5. Estimates a relative depth map and shows it next to the photo.
6. Unprojects the depth map into a coloured point cloud and plots it with
   Plotly (drag to orbit, scroll to zoom).
7. Exports `scene.ply` (binary little-endian PLY, RGB colours).
8. Optionally builds a grid mesh and exports `scene.obj` (vertex colours).
9. Optional cell to copy the exports to Google Drive.

## Exports

| File | Contents | Open with |
| --- | --- | --- |
| `scene.ply` | One coloured point per pixel | MeshLab, Blender, CloudCompare, Windows 3D Viewer |
| `scene.obj` | Grid mesh with `v x y z r g b` vertex colours, depth-jump quads removed | Blender, MeshLab, most 3D tools |

## How it works

- The depth model returns a low-resolution **relative** depth map where larger
  values mean closer to the camera. It is resized to the image size with
  bicubic interpolation and scaled to `[0, 1]`.
- Each pixel `(u, v)` is unprojected with a pinhole model:

  ```text
  fx = fy = (H / 2) / tan(fov / 2)
  z = depth * SCENE_DEPTH
  x = (u - cx) * z / fx
  y = -(v - cy) * z / fy
  ```

  X points right, Y points up, Z points away from the camera.
- `scene.ply` stores one vertex per pixel. `scene.obj` samples the image every
  `MESH_STEP` pixels, splits each grid cell into two triangles, and skips
  cells whose corner depths differ by more than `MAX_JUMP` (object borders).

## Tuning

| Parameter | Default | Effect |
| --- | --- | --- |
| `MODEL_ID` | `depth-anything/Depth-Anything-V2-Small-hf` | Swap in Base or DPT Hybrid Midas for different quality/speed. |
| `MAX_SIDE` | `1024` | Downscale big photos; lower is faster and smaller. |
| `FOV_DEG` | `60.0` | Assumed field of view. Wider FOV spreads the cloud more. |
| `SCENE_DEPTH` | `2.0` | Depth of the farthest pixel in scene units (sets overall scale). |
| `PLOT_STEP` | `4` | Pixel stride for the interactive Plotly view only. |
| `MESH_STEP` | `2` | Pixel stride for the OBJ mesh. Use `1` for full resolution. |
| `MAX_JUMP` | `0.08` | Depth difference (in `[0, 1]` units) above which a quad is dropped. |

## Model licenses

Check the model card before commercial use. Depth Anything V2 Small is
Apache-2.0; the Base and Large variants and DPT Hybrid Midas are
non-commercial.

## Limitations

- This is **2.5D**, not a full 3D scan: one photo cannot see behind objects.
- Depth is relative, not metric. Two photos of the same scene can produce
  clouds at different scales.
- Thin structures, reflective surfaces and transparent objects confuse the
  depth model.
- The point cloud has one point per pixel: it is a coloured surface, not a
  watertight solid. For 3D printing, clean and close the mesh in Blender or
  MeshLab first.

## Repository layout

```text
image-to-3d-colab/
  depth3d.py                          pure-NumPy helpers (unprojection, PLY/OBJ, mesh)
  notebooks/image_to_3d_t4.ipynb      the Colab notebook (self-contained)
  tools/build_notebook.py             rebuilds the notebook; embeds depth3d.py verbatim
  tests/test_depth3d.py               unit tests for the helpers
  requirements.txt
```

The notebook embeds `depth3d.py` so it works standalone in Colab. If you edit
`depth3d.py`, rebuild the notebook:

```bash
python tools/build_notebook.py
```

## Local tests

The helpers only need NumPy, so they can be tested without torch or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v
python tools/build_notebook.py --check
```

The model cells (transformers download, depth inference) are written for Colab
and are not executed by the local test suite.

## License

[MIT](LICENSE)
