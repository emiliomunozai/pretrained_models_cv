# Pretrained Models — YOLO & SAM Workshop

Computer vision workshop covering two foundational pretrained model families:

- **YOLO11** — real-time single-stage object detection (Ultralytics)
- **SAM** — promptable image segmentation (Meta Segment Anything Model)

## Project structure

```
src/
  image_utils.py   # Image loading, display, sample-image downloader
  yolo_utils.py    # YOLO model loading, inference, custom visualisation
  sam_utils.py     # SAM model loading, box/point/auto prompts, mask overlay
yolo_workshop.ipynb   # YOLO detection notebook
sam_workshop.ipynb    # SAM segmentation notebook
images/               # Sample images (auto-downloaded on first run)
```

## Notebooks

| Notebook | Covers |
|----------|--------|
| `yolo_workshop.ipynb` | Object detection, bounding-box visualisation, confidence analysis, instance segmentation |
| `sam_workshop.ipynb` | Automatic segmentation, point prompts, box prompts, YOLO → SAM pipeline |

## Setup

### CPU only
```bash
uv sync
```

### GPU (CUDA 12.8)
```bash
uv sync --group gpu
```

Then open either notebook:

```bash
uv run jupyter notebook yolo_workshop.ipynb
uv run jupyter notebook sam_workshop.ipynb
```

## Key concepts

- **YOLO** predicts class labels + bounding boxes in a single forward pass
- **SAM** is class-agnostic — it segments any object given a point, box, or no prompt at all
- The YOLO + SAM pipeline combines both: YOLO provides fast region proposals, SAM produces fine-grained pixel masks
