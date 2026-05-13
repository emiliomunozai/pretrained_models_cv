import requests
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torchvision.transforms as T


SAMPLE_IMAGES = {
    "bus": "https://ultralytics.com/images/bus.jpg",
    "zidane": "https://ultralytics.com/images/zidane.jpg",
}


def load_image(path):
    """Load an image with PIL in RGB mode."""
    return Image.open(path).convert("RGB")


def load_image_array(path):
    """Load an image as an (H, W, 3) uint8 numpy array."""
    return np.array(load_image(path))


def load_image_tensor(path, size=(224, 224)):
    """Load, resize, and return a normalized float tensor (C, H, W)."""
    transform = T.Compose([
        T.Resize(size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(load_image(path))


def plot_images(images, titles=None, figsize=(15, 5)):
    """Display a list of images (PIL, numpy array, or tensor) in a row."""
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for i, (ax, img) in enumerate(zip(axes, images)):
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).cpu().numpy()
            img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.axis("off")
        if titles:
            ax.set_title(titles[i], fontsize=12)
    plt.tight_layout()
    plt.show()


def download_sample_images(dest="images"):
    """Download workshop sample images; cached on disk after the first run.

    Returns a dict mapping name -> Path.
    """
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    paths = {}
    for name, url in SAMPLE_IMAGES.items():
        out = dest / f"{name}.jpg"
        if not out.exists():
            print(f"Downloading {name}.jpg ...")
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            out.write_bytes(resp.content)
            print(f"  Saved -> {out}")
        else:
            print(f"  {name}.jpg already cached")
        paths[name] = out
    return paths
