"""Download Tiny-GenImage and arrange it the way the training code expects.

Resulting layout, under the ``data_root`` of ``paths.yaml``::

    tinygenimage/<generator folder>/{train,test}/{ai,nature}/
    tinygenimage_merged/{train,test}/{ai,nature}/
"""

import shutil
from pathlib import Path

import kagglehub

from detector.configs import CLASS_NAMES, GENERATOR_DIRS, load_paths

KAGGLE_DATASET = 'yangsangtai/tiny-genimage'


def download(destination):
    """Fetch the archive from Kaggle and move its generator folders.

    Args:
        destination (Path): folder that receives one sub-folder per generator.
    """
    source = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    destination.mkdir(parents=True, exist_ok=True)
    for folder in GENERATOR_DIRS.values():
        if (destination / folder).exists():
            continue
        # the archive may nest the generator folders one level deeper
        matches = [p for p in source.rglob(folder) if p.is_dir()]
        if not matches:
            raise FileNotFoundError(f'{folder} not found under {source}')
        shutil.move(matches[0], destination / folder)


def rename_validation_split(destination):
    """Rename each ``val`` folder to ``test``, the name used in the thesis.

    Args:
        destination (Path): folder holding the generator folders.
    """
    for folder in GENERATOR_DIRS.values():
        val = destination / folder / 'val'
        if val.exists():
            val.rename(destination / folder / 'test')


def merge(source, destination):
    """Copy the images of all generators into a single dataset.

    Args:
        source (Path): folder holding the generator folders.
        destination (Path): folder of the merged dataset.
    """
    for folder in GENERATOR_DIRS.values():
        for split in ('train', 'test'):
            for class_name in CLASS_NAMES:
                shutil.copytree(source / folder / split / class_name,
                                destination / split / class_name, dirs_exist_ok=True)


def count_images(root):
    """Print the number of files per split and class.

    Args:
        root (Path): dataset folder containing ``train`` and ``test``.
    """
    counts = {
        f'{split}/{class_name}': sum(1 for _ in (root / split / class_name).iterdir())
        for split in ('train', 'test') for class_name in CLASS_NAMES
    }
    print(root.name, counts)


def main():
    """Download, rename and merge the dataset, then report its size."""
    data_root = load_paths()['data_root']
    per_generator = data_root / 'tinygenimage'
    merged = data_root / 'tinygenimage_merged'

    download(per_generator)
    rename_validation_split(per_generator)
    merge(per_generator, merged)

    for folder in GENERATOR_DIRS.values():
        count_images(per_generator / folder)
    count_images(merged)


if __name__ == '__main__':
    main()
