from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import SAM

# All weights are stored here; ultralytics downloads directly to this path.
MODELS_DIR = Path(__file__).parent.parent / "models"


def load_sam_model(model_name="mobile_sam.pt"):
    """Load a SAM model from models/; downloads there on first call.

    Options (size / accuracy trade-off):
      mobile_sam.pt  9.8 MB   fastest, ideal for demos
      sam_b.pt       91 MB    SAM Base
      sam_l.pt       375 MB   SAM Large (most accurate)
      sam2_b.pt      39 MB    SAM2 Base (Meta SAM2)
    """
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / model_name
    model = SAM(str(model_path))
    print(f"Loaded: {model_name}  |  {model_path}")
    return model


def run_sam_boxes(model, source, boxes, verbose=False):
    """Segment objects using bounding-box prompts.

    boxes: list of [x1, y1, x2, y2] in pixel coordinates.
    """
    results = model.predict(source, bboxes=boxes, verbose=verbose)
    return results[0]


def run_sam_points(model, source, points, labels, verbose=False):
    """Segment objects using point prompts.

    points: list of [x, y] pixel coordinates.
    labels: 1 = foreground, 0 = background.
    """
    results = model.predict(source, points=points, labels=labels, verbose=verbose)
    return results[0]


def run_sam_automatic(model, source, verbose=False):
    """Run SAM with no prompts — segments everything it can find."""
    results = model.predict(source, verbose=verbose)
    return results[0]


def _mask_color(seed):
    return np.random.default_rng(seed + 42).random(3)


def extract_masks(result, image_hw):
    """Pull binary masks out of a Results object, resized to image_hw = (H, W)."""
    if result.masks is None:
        return []
    h, w = image_hw
    masks = []
    for m in result.masks.data:
        arr = m.cpu().numpy()
        if arr.shape != (h, w):
            pil_m = Image.fromarray((arr * 255).astype(np.uint8)).resize(
                (w, h), Image.NEAREST
            )
            arr = np.array(pil_m) > 0
        masks.append(arr.astype(bool))
    return masks


def make_overlay(image, masks, alpha=0.5):
    """Blend binary masks onto an RGB image using distinct random colours."""
    canvas = image.astype(np.float32).copy()
    for i, mask in enumerate(masks):
        color = _mask_color(i) * 255
        canvas[mask] = (1 - alpha) * canvas[mask] + alpha * color
    return np.clip(canvas, 0, 255).astype(np.uint8)


def plot_sam_results(image_path, result, figsize=(14, 7), title="SAM Segmentation"):
    """Side-by-side: original image | mask overlay."""
    img = np.array(Image.open(image_path).convert("RGB"))
    masks = extract_masks(result, img.shape[:2])

    if not masks:
        print("No masks returned — try a different prompt or model.")
        return

    overlay = make_overlay(img, masks)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    ax1.imshow(img)
    ax1.set_title("Original", fontsize=13)
    ax1.axis("off")
    ax2.imshow(overlay)
    n = len(masks)
    ax2.set_title(f"{title}  ({n} mask{'s' if n != 1 else ''})", fontsize=13)
    ax2.axis("off")
    plt.tight_layout()
    plt.show()


def plot_individual_masks(image_path, result, max_masks=6, figsize=(15, 5)):
    """Show each mask individually overlaid on the image."""
    img = np.array(Image.open(image_path).convert("RGB"))
    masks = extract_masks(result, img.shape[:2])[:max_masks]

    if not masks:
        print("No masks to display.")
        return

    n = len(masks)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for i, (ax, mask) in enumerate(zip(axes, masks)):
        overlay = make_overlay(img, [mask], alpha=0.6)
        ax.imshow(overlay)
        ax.set_title(f"Mask {i + 1}", fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
