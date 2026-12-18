"""Experiment settings and file-system paths.

Hyperparameters are grouped into named presets, one per experiment of the thesis
(`PRESETS`). Paths are read from ``paths.yaml`` so that the same code runs on a
workstation and on the cluster.
"""

import os
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# folder names are those of the tiny-genimage archive
GENERATOR_DIRS = {
    'biggan': 'imagenet_ai_0419_biggan',
    'vqdm': 'imagenet_ai_0419_vqdm',
    'sdv5': 'imagenet_ai_0424_sdv5',
    'wukong': 'imagenet_ai_0424_wukong',
    'adm': 'imagenet_ai_0508_adm',
    'glide': 'imagenet_glide',
    'midjourney': 'imagenet_midjourney',
}
GENERATORS = tuple(GENERATOR_DIRS)
MERGED = 'merged'

# ImageFolder sorts folders alphabetically, so 'ai' is label 0 and 'nature' label 1
CLASS_NAMES = ('ai', 'nature')
AI_LABEL = 0

DINOV2_BASE = 'facebook/dinov2-base'
DINOV2_SMALL = 'facebook/dinov2-small'
DINOV2_TOKEN_DIM = {DINOV2_BASE: 768, DINOV2_SMALL: 384}

# (mean, std) per RGB channel; 'half' was used by every run before 22 april 2025
NORMALIZATIONS = {
    'imagenet': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    'half': ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def load_paths(path_file=REPO_ROOT / 'paths.yaml'):
    """Read the project paths.

    Args:
        path_file: YAML file mapping a path name to a location.

    Returns:
        dict[str, Path]: absolute path for each entry. ``BCS_<NAME>`` environment
        variables take precedence over the file.
    """
    entries = yaml.safe_load(Path(path_file).read_text())
    return {
        name: REPO_ROOT / Path(os.environ.get(f'BCS_{name.upper()}', value)).expanduser()
        for name, value in entries.items()
    }


@dataclass(frozen=True)
class Config:
    """Settings of one experiment.

    The ``*_grid`` fields hold the values swept by the experiment; the scalar field
    of the same name is the value used when that quantity is held fixed.
    """

    experiment: str
    generators: tuple = GENERATORS
    normalization: str = 'imagenet'
    image_size: int = 224

    dinov2_name: str = DINOV2_SMALL
    num_layers: int = 1
    hidden_size: int = 384
    additional_tokens: int = 10
    # the width sweep keeps the linear layer even when the sizes already match,
    # so that all its models share the same architecture
    force_adapter: bool = False

    batch_size: int = 16
    learning_rate: float = 4e-4
    cosine_annealing: bool = True
    epochs: int = 30
    repeats: int = 1
    seed: int = 42
    num_workers: int = 4

    additional_tokens_grid: tuple = ()
    num_layers_grid: tuple = ()
    hidden_size_grid: tuple = ()
    # wider models need more epochs, one entry per hidden size
    epochs_grid: tuple = ()
    noise_std_grid: tuple = ()
    jpeg_quality_grid: tuple = ()

    tsne_every: int = 5
    tsne_split: str = 'test'

    @property
    def use_adapter(self):
        """bool: whether a linear layer maps DINOv2 tokens to the LLaMA width."""
        return self.force_adapter or self.hidden_size != DINOV2_TOKEN_DIM[self.dinov2_name]


NOISE_STDS = (0.01, 0.05, 0.1, 0.3, 0.5, 1)
JPEG_QUALITIES = (100, 95, 85, 70, 50, 30, 10, 1)

_DEGRADATION = Config(
    experiment='gaussian_noise', generators=('midjourney', 'wukong'),
    dinov2_name=DINOV2_BASE, num_layers=6, hidden_size=768, additional_tokens=8,
    batch_size=32, epochs=40, noise_std_grid=NOISE_STDS,
)

# values recovered from the slurm logs and the commit recorded by each run
PRESETS = {
    # accuracy per generator and token count (table of section 6.1.1, figure 11)
    'tokens': Config(
        experiment='tokens', normalization='half',
        dinov2_name=DINOV2_BASE, num_layers=1, hidden_size=768,
        batch_size=128, epochs=30, additional_tokens_grid=(0, 10, 30, 50),
    ),
    # fifteen trainings per token count on one generator (figure 12)
    'tokens_repeated': Config(
        experiment='tokens', generators=('midjourney',), normalization='half',
        num_layers=2, batch_size=128, epochs=30, repeats=15,
        additional_tokens_grid=(0, 10, 30),
    ),
    # depth of the decoder (figure 13)
    'num_layers': Config(
        experiment='num_layers', generators=('midjourney',),
        additional_tokens=10, epochs=20, repeats=16, num_layers_grid=(1, 6, 12, 16),
    ),
    # train on one generator, test on all of them (figures 14 to 17)
    'cross_generator': Config(
        experiment='cross_generator', normalization='half',
        num_layers=4, epochs=35, additional_tokens_grid=(0, 10, 30, 50),
    ),
    # degraded test images, clean training images (figure 19)
    'gaussian_noise': _DEGRADATION,
    'jpeg': replace(_DEGRADATION, experiment='jpeg', noise_std_grid=(),
                    jpeg_quality_grid=JPEG_QUALITIES),
    # constant against cosine-annealed learning rate (figure 10)
    'lr_schedule': Config(
        experiment='lr_schedule', generators=('wukong',),
        num_layers=12, additional_tokens=16, epochs=30,
    ),
    # projection of the last token during training (figures 22 and 23)
    'tsne': Config(
        experiment='tsne', generators=('midjourney',), normalization='half',
        num_layers=12, additional_tokens=5, epochs=30,
    ),
    # width of the decoder, not discussed in the thesis
    'hidden_size': Config(
        experiment='hidden_size', generators=('midjourney',),
        dinov2_name=DINOV2_BASE, num_layers=2, additional_tokens=30,
        force_adapter=True, repeats=2,
        hidden_size_grid=(384, 768, 1536), epochs_grid=(100, 200, 300),
    ),
}


def debug_config(config):
    """Shrink a preset to a run of a few minutes that still covers every code path.

    Args:
        config: preset to shrink.

    Returns:
        Config: one generator, one epoch, one repeat and two values per grid.
    """
    grids = {name: getattr(config, name)[:2] for name in vars(config) if name.endswith('_grid')}
    if grids['epochs_grid']:
        grids['epochs_grid'] = (1, 1)
    return replace(config, generators=config.generators[:1], epochs=1, repeats=1, **grids)
