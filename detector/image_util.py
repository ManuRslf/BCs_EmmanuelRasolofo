"""Dataset loading, image transforms and image-level figures."""

import io

import matplotlib
matplotlib.use('Agg')  # cluster nodes have no display
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from sklearn.manifold import TSNE
from torchvision.datasets import ImageFolder

from detector.configs import CLASS_NAMES, GENERATOR_DIRS, MERGED, NORMALIZATIONS, load_paths

TSNE_PERPLEXITY = 30
TSNE_SEED = 42


class GaussianNoise:
    """Add Gaussian noise to an image tensor with values in [0, 1]."""

    def __init__(self, std: float):
        """Args: std: standard deviation of the noise."""
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return a noisy copy of `tensor`, same shape, not clipped to [0, 1]."""
        return tensor + torch.randn_like(tensor) * self.std


class JPEGCompression:
    """Encode and decode a PIL image with JPEG."""

    def __init__(self, quality: int):
        """Args: quality: JPEG quality, from 1 (worst) to 100 (best)."""
        self.quality = quality

    def __call__(self, image: Image.Image) -> Image.Image:
        """Return `image` after a JPEG round trip."""
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=self.quality)
        buffer.seek(0)
        return Image.open(buffer)


def build_transform(image_size: int, normalization: str,
                    noise_std: float = None, jpeg_quality: int = None) -> transforms.Compose:
    """Build the preprocessing pipeline, with at most one degradation.

    Args:
        image_size: side of the square output image.
        normalization: key of `configs.NORMALIZATIONS`.
        noise_std: standard deviation of the added Gaussian noise, if any.
        jpeg_quality: quality of the JPEG compression, if any.

    Returns:
        Transform from a PIL image to a tensor of shape (3, image_size, image_size).
    """
    steps = [transforms.Resize((image_size, image_size))]
    if jpeg_quality is not None:
        steps.append(JPEGCompression(jpeg_quality))
    steps.append(transforms.ToTensor())
    if noise_std is not None:
        # added before normalization so that std is expressed on the [0, 1] pixel scale
        steps.append(GaussianNoise(noise_std))
    steps.append(transforms.Normalize(*NORMALIZATIONS[normalization]))
    return transforms.Compose(steps)


def load_tinygen_image(generator: str, split: str, transform=None) -> ImageFolder:
    """Load one split of Tiny-GenImage.

    Args:
        generator: name of a generator, or 'merged' for all of them together.
        split: 'train' or 'test'.
        transform: preprocessing applied to each image.

    Returns:
        Dataset of (image, label) pairs, with labels ordered as `configs.CLASS_NAMES`.
    """
    if split not in ('train', 'test'):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    data_root = load_paths()['data_root']
    if generator == MERGED:
        root = data_root / 'tinygenimage_merged'
    elif generator in GENERATOR_DIRS:
        root = data_root / 'tinygenimage' / GENERATOR_DIRS[generator]
    else:
        raise ValueError(f'unknown generator {generator!r}, expected one of '
                         f'{(*GENERATOR_DIRS, MERGED)}')
    return ImageFolder(root=root / split, transform=transform)


def plot_token_tsne(embeddings: np.ndarray, labels: np.ndarray, title: str, path):
    """Project token embeddings to two dimensions and save the scatter plot.

    Args:
        embeddings: array of shape (N, hidden_size), one last token per image.
        labels: array of shape (N,) with the true class indices.
        title: title of the figure.
        path (Path): output file.
    """
    points = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY,
                  random_state=TSNE_SEED).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, class_name in enumerate(CLASS_NAMES):
        selected = labels == label
        ax.scatter(points[selected, 0], points[selected, 1], s=8, label=class_name)
    ax.set(title=title, xlabel='Component 1', ylabel='Component 2')
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def plot_degradations(path, generator: str = MERGED, noise_std: float = 0.2,
                      jpeg_quality: int = 70, image_size: int = 224):
    """Save one training image next to its noisy and compressed versions.

    Args:
        path (Path): output file.
        generator: dataset the image is taken from.
        noise_std: standard deviation of the Gaussian noise.
        jpeg_quality: JPEG quality.
        image_size: side of the displayed images.
    """
    image, _ = load_tinygen_image(generator, 'train')[0]
    resized = transforms.Resize((image_size, image_size))(image)
    noisy = GaussianNoise(noise_std)(transforms.ToTensor()(resized))
    panels = {
        'Original': resized,
        f'Gaussian noise, std {noise_std}': noisy.clamp(0, 1).permute(1, 2, 0).numpy(),
        f'JPEG, quality {jpeg_quality}': JPEGCompression(jpeg_quality)(resized),
    }
    fig, axes = plt.subplots(1, len(panels), figsize=(9, 3.3))
    for ax, (title, panel) in zip(axes, panels.items()):
        ax.imshow(panel)
        ax.set_title(title)
        ax.axis('off')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    plot_degradations(load_paths()['output_dir'] / 'degradations.png')
