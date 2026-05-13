from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from ultralytics import YOLO

# All weights are stored here; ultralytics downloads directly to this path.
MODELS_DIR = Path(__file__).parent.parent / "models"


def load_yolo_model(model_name="yolo11n.pt"):
    """Load a YOLO model from models/; downloads there on first call.

    Options: yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11n-seg.pt, ...
    """
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / model_name
    model = YOLO(str(model_path))
    print(f"Loaded {model_name}  |  task: {model.task}  |  {model_path}")
    return model


def run_detection(model, source, conf=0.25, verbose=False):
    """Run YOLO inference and return the first Results object."""
    results = model.predict(source, conf=conf, verbose=verbose)
    return results[0]


def get_detections(result):
    """Unpack a Results object into a plain list of dicts."""
    names = result.names
    dets = []
    for box in result.boxes:
        dets.append({
            "xyxy": box.xyxy[0].cpu().numpy().tolist(),
            "conf": float(box.conf[0].cpu()),
            "class_id": int(box.cls[0].cpu()),
            "class_name": names[int(box.cls[0].cpu())],
        })
    return dets


def plot_detections(image_path, result, figsize=(12, 8), title="YOLO Detections"):
    """Draw colour-coded bounding boxes on the original image."""
    img = np.array(Image.open(image_path).convert("RGB"))
    dets = get_detections(result)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(img)
    ax.set_title(f"{title}  ({len(dets)} objects detected)", fontsize=14)
    ax.axis("off")

    cmap = plt.get_cmap("tab20", max(len(result.names), 1))

    for det in dets:
        x1, y1, x2, y2 = det["xyxy"]
        color = cmap(det["class_id"] % 20)
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)
        label = f"{det['class_name']} {det['conf']:.2f}"
        ax.text(
            x1, max(y1 - 6, 0), label,
            color="white", fontsize=8, fontweight="bold",
            bbox=dict(facecolor=color, alpha=0.85, pad=2, boxstyle="round"),
        )

    plt.tight_layout()
    plt.show()


def count_detections(dets):
    """Return per-class detection counts, sorted by frequency (descending)."""
    counts = {}
    for d in dets:
        counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
    return dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))


def plot_confidence_histogram(dets, bins=20):
    """Plot a histogram of detection confidence scores."""
    if not dets:
        print("No detections to plot.")
        return
    scores = [d["conf"] for d in dets]
    plt.figure(figsize=(7, 4))
    plt.hist(scores, bins=bins, color="steelblue", edgecolor="white")
    plt.xlabel("Confidence", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Detection Confidence Distribution", fontsize=13)
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.show()
