"""Draw the result figures of the thesis from the CSV files of ``results/``.

Example::

    python analysis/plot_figures.py --language fr
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / 'results'

LABELS = {'adm': 'ADM', 'biggan': 'BigGAN', 'glide': 'GLIDE', 'midjourney': 'Midjourney',
          'sdv5': 'SD v1.5', 'vqdm': 'VQDM', 'wukong': 'Wukong'}
# token count used by the precision, recall and f1 figures
CROSS_TOKENS = 10
REPEATED_TOKENS = (0, 10, 30)
# the run shown in the thesis; the other job of the file is discussed in the text
DEGRADATION_JOB = 315789

# french version of the labels; a label missing here is the same in both languages
FRENCH = {
    'Additional tokens': 'Tokens additionnels',
    'JPEG quality': 'Qualité JPEG',
    'LLaMA layers': 'Couches de LLaMA',
    'Mean training loss': "Perte moyenne d'entraînement",
    'Noise standard deviation': 'Écart-type du bruit',
    'Precision (%)': 'Précision (%)',
    'Recall (%)': 'Rappel (%)',
    'Test generator': 'Générateur de test',
    'Training generator': "Générateur d'entraînement",
    'mean': 'moyenne',
    '± 1 std. dev. across generators': '± 1 écart-type entre générateurs',
    '± 1 std. dev. over 15 trainings': '± 1 écart-type sur 15 entraînements',
    '± 1 std. dev. over 16 trainings': '± 1 écart-type sur 16 entraînements',
}

BLUE, ORANGE = '#257de0', '#f47230'
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
SEQUENTIAL = LinearSegmentedColormap.from_list('blues', ['#f3f7fd', '#8fbcf0', BLUE, '#0d3a73'])

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'pdf.fonttype': 42,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'lines.linewidth': 1.8, 'lines.markersize': 5, 'legend.frameon': False,
})


def read(name):
    """Return the result file `name` as a data frame."""
    return pd.read_csv(RESULTS_DIR / f'{name}.csv')


class CommaFormatter(ScalarFormatter):
    """Tick labels with a decimal comma."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace('.', ',')


def to_french(fig):
    """Translate the labels of `fig` and write its decimal numbers with a comma."""
    for ax in fig.axes:
        ax.set(xlabel=FRENCH.get(ax.get_xlabel(), ax.get_xlabel()),
               ylabel=FRENCH.get(ax.get_ylabel(), ax.get_ylabel()))
        for text in ax.texts:
            text.set_text(text.get_text().replace('.', ','))
        for text in ax.get_legend().get_texts() if ax.get_legend() else ():
            text.set_text(FRENCH.get(text.get_text(), text.get_text()))
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(CommaFormatter())


def legend_above(ax):
    """Put the legend above the axes, where it cannot hide data."""
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0.2)


def plot_mean_band(groups, xlabel, band_label, show_points):
    """Draw the mean accuracy with a band of one standard deviation.

    Args:
        groups: pandas group-by of accuracies, keyed by the swept value.
        xlabel: label of the horizontal axis.
        band_label: legend entry describing what the deviation is taken over.
        show_points: also draw each accuracy as a dot.

    Returns:
        Figure with accuracies in percent.
    """
    mean, std = 100 * groups.mean(), 100 * groups.std()
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.fill_between(mean.index, mean - std, mean + std, color=BLUE, alpha=0.15,
                    linewidth=0, label=band_label)
    if show_points:
        for x, values in groups:
            ax.scatter([x] * len(values), 100 * values, s=9, color=BLUE, alpha=0.35, linewidth=0)
    ax.plot(mean.index, mean, marker='o', color=BLUE, label='mean')
    ax.set(xlabel=xlabel, ylabel='Accuracy (%)', xticks=list(mean.index))
    legend_above(ax)
    return fig


def plot_heatmap(matrix, colorbar_label, vmin, value_format):
    """Draw a train-by-test matrix with the value written in each cell.

    Args:
        matrix: data frame with training generators as rows, test generators as columns,
            in percent.
        colorbar_label: name of the metric.
        vmin: value mapped to the lightest color.
        value_format: format of the cell labels.

    Returns:
        Figure.
    """
    matrix = matrix.loc[list(LABELS), list(LABELS)]
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    image = ax.imshow(matrix, cmap=SEQUENTIAL, vmin=vmin, vmax=100, aspect='auto')
    for row, column in np.ndindex(matrix.shape):
        value = matrix.iat[row, column]
        is_dark = (value - vmin) / (100 - vmin) > 0.55
        ax.text(column, row, format(value, value_format), ha='center', va='center',
                fontsize=8, color='white' if is_dark else INK)
    ticks = range(len(LABELS))
    ax.set_xticks(ticks, LABELS.values(), rotation=30, ha='right', rotation_mode='anchor')
    ax.set_yticks(ticks, LABELS.values())
    # white gaps between the cells
    ax.set_xticks(np.arange(len(LABELS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(LABELS) + 1) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='both', length=0)
    ax.spines[:].set_visible(False)
    ax.set(xlabel='Test generator', ylabel='Training generator')
    colorbar = fig.colorbar(image, ax=ax, label=colorbar_label, pad=0.02)
    colorbar.outline.set_visible(False)
    return fig


def lr_schedule():
    """Training loss with a constant and a cosine-annealed learning rate (figure 10)."""
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    names = {'constant': 'constant (Adam)', 'cosine': 'cosine annealing (AdamW)'}
    for (schedule, group), color in zip(read('lr_schedule').groupby('schedule'), (ORANGE, BLUE)):
        ax.plot(group['epoch'], group['loss'], color=color, label=names[schedule])
    ax.set(yscale='log', xlabel='Epoch', ylabel='Mean training loss')
    legend_above(ax)
    return fig


def tokens():
    """Accuracy averaged over the generators, per token count (figure 11)."""
    return plot_mean_band(read('tokens').groupby('additional_tokens')['accuracy'],
                          'Additional tokens', '± 1 std. dev. across generators', False)


def tokens_repeated():
    """Accuracy over repeated trainings on Midjourney, per token count (figure 12)."""
    results = read('tokens_repeated')
    results = results[results['additional_tokens'].isin(REPEATED_TOKENS)]
    return plot_mean_band(results.groupby('additional_tokens')['accuracy'],
                          'Additional tokens', '± 1 std. dev. over 15 trainings', True)


def num_layers():
    """Accuracy over repeated trainings, per number of LLaMA layers (figure 13)."""
    return plot_mean_band(read('num_layers').groupby('num_layers')['accuracy'],
                          'LLaMA layers', '± 1 std. dev. over 16 trainings', True)


def cross_metric(metric, label):
    """Matrix of one metric of the generated class, at ten tokens (figures 14 to 16)."""
    results = read('cross_generator')
    results = results[results['additional_tokens'] == CROSS_TOKENS]
    matrix = 100 * results.pivot(index='train_generator', columns='test_generator', values=metric)
    return plot_heatmap(matrix, label, vmin=0, value_format='.0f')


def cross_accuracy():
    """Matrix of accuracies averaged over the four token counts (figure 17)."""
    matrix = 100 * read('cross_generator').pivot_table(
        index='train_generator', columns='test_generator', values='accuracy')
    return plot_heatmap(matrix, 'Accuracy (%)', vmin=45, value_format='.1f')


def cross_resnet50():
    """Matrix of the published ResNet-50 accuracies (figure 18)."""
    return plot_heatmap(read('genimage_resnet50').set_index('train_generator'),
                        'Accuracy (%)', vmin=45, value_format='.1f')


def degradation(level, xlabel):
    """Accuracy against the strength of one degradation (figure 19)."""
    results = read('degradation')
    results = results[(results['job'] == DEGRADATION_JOB) & results[level].notna()]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for generator, color in (('midjourney', BLUE), ('wukong', ORANGE)):
        group = results[results['train_generator'] == generator].sort_values(level)
        ax.plot(group[level], 100 * group['accuracy'], marker='o', color=color,
                label=LABELS[generator])
    ax.set(xlabel=xlabel, ylabel='Accuracy (%)', ylim=(40, 100))
    legend_above(ax)
    return fig


FIGURES = {
    'lr_schedule': lr_schedule,
    'tokens': tokens,
    'tokens_repeated': tokens_repeated,
    'num_layers': num_layers,
    'cross_recall': lambda: cross_metric('recall_ai', 'Recall (%)'),
    'cross_precision': lambda: cross_metric('precision_ai', 'Precision (%)'),
    'cross_f1': lambda: cross_metric('f1_ai', 'F1-score (%)'),
    'cross_accuracy': cross_accuracy,
    'cross_resnet50': cross_resnet50,
    'gaussian_noise': lambda: degradation('noise_std', 'Noise standard deviation'),
    'jpeg': lambda: degradation('jpeg_quality', 'JPEG quality'),
}


def main():
    """Draw the requested figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--language', default='en', choices=('en', 'fr'))
    parser.add_argument('--output', type=Path, help='default: report/figures/<language>')
    parser.add_argument('--format', default='pdf', choices=('pdf', 'png', 'svg'))
    parser.add_argument('--only', nargs='+', choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()

    output = args.output or REPO_ROOT / 'report' / 'figures' / args.language
    output.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        figure = FIGURES[name]()
        if args.language == 'fr':
            to_french(figure)
        # a fixed creation date keeps the pdf files identical from one run to the next
        metadata = {'CreationDate': None} if args.format == 'pdf' else None
        figure.savefig(output / f'{name}.{args.format}', bbox_inches='tight', dpi=200,
                       metadata=metadata)
        plt.close(figure)
        print(output / f'{name}.{args.format}')


if __name__ == '__main__':
    main()
