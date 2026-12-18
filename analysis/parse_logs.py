"""Extract the results of the thesis from the SLURM logs.

The original runs only printed their metrics. This script turns these logs into the
CSV files of ``results/``, which every figure and table is built from::

    python analysis/parse_logs.py <folder containing the slurm-*.out files>
"""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / 'results'

# slurm job ids behind each result file
EVALUATION_LOGS = {
    'tokens.csv': (293453,),
    'tokens_repeated.csv': (294936,),
    'num_layers.csv': (309904,),
    'cross_generator.csv': (295818,),
    # 315789 is the run shown in the thesis, 317141 a later run with more epochs
    'degradation.csv': (315789, 317141),
}
LOSS_LOGS = {'lr_schedule.csv': 303736}

FIELDS = ('job', 'train_generator', 'test_generator', 'num_layers', 'additional_tokens',
          'noise_std', 'jpeg_quality', 'repeat',
          'accuracy', 'precision_ai', 'recall_ai', 'f1_ai')

# the wording of the logs changed over time, hence the alternatives
GENERATOR = re.compile(r"Using (\w+) DATASET|Dataset utilisé '(\w+)'")
TOKENS = re.compile(r'Additional tokens : (\d+)|avec (\d+) tokens additionnels')
LAYERS = re.compile(r'avec (\d+) couche')
NOISE = re.compile(r'STD -> ([\d.]+)')
QUALITY = re.compile(r'Quality -> (\d+)')
ACCURACY = re.compile(r'Accuracy : ([\d.]+)(?:.*> (\w+))?')
AI_CLASS = re.compile(r'\s+ia\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)')
EPOCH_LOSS = re.compile(r'Epoch (\d+) - Loss moyenne: ([\d.e-]+)')


def first_group(match):
    """Return the only group of `match` that captured something."""
    return next(group for group in match.groups() if group is not None)


def parse_evaluations(path, job):
    """Read every evaluation printed in a log.

    Args:
        path (Path): log file.
        job (int): SLURM job id, copied to each row.

    Returns:
        list[dict]: one row per evaluation, keyed by `FIELDS`.
    """
    rows, seen = [], Counter()
    state = dict.fromkeys(FIELDS[:-4], '')
    state['job'] = job
    for line in path.read_text(errors='replace').splitlines():
        if match := GENERATOR.search(line):
            state['train_generator'] = first_group(match)
        elif match := TOKENS.search(line):
            state['additional_tokens'] = int(first_group(match))
        elif match := LAYERS.search(line):
            state['num_layers'] = int(match[1])
        elif match := NOISE.match(line):
            state.update(noise_std=float(match[1]), jpeg_quality='')
        elif match := QUALITY.match(line):
            state.update(jpeg_quality=int(match[1]), noise_std='')
        elif match := ACCURACY.match(line):
            row = dict(state, test_generator=match[2] or state['train_generator'])
            setting = tuple(row[field] for field in FIELDS[:-5])
            row.update(repeat=seen[setting], accuracy=float(match[1]))
            seen[setting] += 1
            rows.append(row)
        elif rows and 'f1_ai' not in rows[-1] and (match := AI_CLASS.match(line)):
            # generated images are the positive class of the thesis
            rows[-1].update(zip(FIELDS[-3:], map(float, match.groups())))
    return rows


def parse_losses(path):
    """Read the training losses of the learning-rate comparison.

    Args:
        path (Path): log of a constant-rate training followed by a cosine one.

    Returns:
        list[dict]: rows with the schedule, the epoch and the mean loss.
    """
    rows, schedules = [], iter(('constant', 'cosine'))
    for epoch, loss in EPOCH_LOSS.findall(path.read_text(errors='replace')):
        if int(epoch) == 0:
            schedule = next(schedules)
        rows.append(dict(schedule=schedule, epoch=int(epoch), loss=float(loss)))
    return rows


def write_csv(path, rows):
    """Write `rows` to `path`, leaving out the columns that are always empty."""
    fields = [field for field in rows[0] if any(row[field] != '' for row in rows)]
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{path.name}: {len(rows)} rows')


def main():
    """Rebuild every result file from the logs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('log_dir', type=Path, help='folder containing the slurm-*.out files')
    log_dir = parser.parse_args().log_dir

    RESULTS_DIR.mkdir(exist_ok=True)
    for name, jobs in EVALUATION_LOGS.items():
        rows = [row for job in jobs
                for row in parse_evaluations(log_dir / f'slurm-{job}.out', job)]
        write_csv(RESULTS_DIR / name, rows)
    for name, job in LOSS_LOGS.items():
        write_csv(RESULTS_DIR / name, parse_losses(log_dir / f'slurm-{job}.out'))


if __name__ == '__main__':
    main()
