"""Run one experiment of the thesis.

Example::

    python main.py --preset cross_generator --generators biggan vqdm
"""

import argparse
import time
from dataclasses import asdict, replace

from detector.configs import GENERATORS, MERGED, PRESETS, debug_config, load_paths
from detector.util import EXPERIMENTS, RunLogger, get_device

WANDB_PROJECT = 'Encoder-DecoderProject'


def parse_args():
    """Parse the command line.

    Returns:
        argparse.Namespace: preset name and optional overrides.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--preset', required=True, choices=PRESETS, help='experiment to run')
    parser.add_argument('--generators', nargs='+', choices=(*GENERATORS, MERGED),
                        help='restrict the training generators of the preset')
    parser.add_argument('--tsne-split', choices=('train', 'test'),
                        help='images projected by the tsne preset')
    parser.add_argument('--seed', type=int, help='seed of the first repetition')
    parser.add_argument('--debug', action='store_true', help='one short run, to check the setup')
    parser.add_argument('--save-checkpoints', action='store_true',
                        help='keep the trained weights under checkpoint_dir')
    parser.add_argument('--wandb', action='store_true', help='also log to Weights & Biases')
    return parser.parse_args()


def main():
    """Build the configuration from the command line and run the experiment."""
    args = parse_args()
    config = PRESETS[args.preset]
    if args.debug:
        config = debug_config(config)
    if args.generators:
        config = replace(config, generators=tuple(args.generators))
    if args.tsne_split:
        config = replace(config, tsne_split=args.tsne_split)
    if args.seed is not None:
        config = replace(config, seed=args.seed)

    run_name = f"{args.preset}_{'-'.join(config.generators)}_{time.strftime('%Y%m%d-%H%M%S')}"
    paths = load_paths()
    output_dir = paths['output_dir'] / run_name
    checkpoint_dir = paths['checkpoint_dir'] / run_name if args.save_checkpoints else None
    print(f'device: {get_device()}\noutput: {output_dir}')
    for name, value in asdict(config).items():
        print(f'  {name}: {value}')

    wandb_run = None
    if args.wandb:
        # imported on demand so that wandb stays optional
        import wandb
        wandb_run = wandb.init(project=WANDB_PROJECT, name=run_name, config=asdict(config))

    EXPERIMENTS[config.experiment](config, RunLogger(output_dir, checkpoint_dir, wandb_run))

    if wandb_run:
        wandb_run.finish()


if __name__ == '__main__':
    main()
