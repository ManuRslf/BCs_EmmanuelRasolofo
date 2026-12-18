"""Training, evaluation and the experiments of the thesis.

Every experiment varies one quantity of a `Config` and writes one row per
evaluation to a CSV file, so that figures never depend on hand-copied numbers.
"""

import csv
import random
from dataclasses import asdict, replace

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from torch import nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from transformers import LlamaConfig

from detector.configs import AI_LABEL, CLASS_NAMES, GENERATORS, Config
from detector.CustomClassifier import CustomClassifier
from detector.image_util import build_transform, load_tinygen_image, plot_token_tsne

RESULT_FIELDS = (
    'experiment', 'train_generator', 'test_generator', 'normalization', 'dinov2_name',
    'num_layers', 'hidden_size', 'additional_tokens', 'batch_size', 'epochs',
    'cosine_annealing', 'repeat', 'seed', 'noise_std', 'jpeg_quality',
    'accuracy', 'precision_ai', 'recall_ai', 'f1_ai',
)
LOSS_FIELDS = ('experiment', 'train_generator', 'cosine_annealing', 'seed', 'epoch', 'loss')


class RunLogger:
    """Write results to CSV files, with optional checkpoints and wandb logging."""

    def __init__(self, output_dir, checkpoint_dir=None, wandb_run=None):
        """Create the output folder.

        Args:
            output_dir (Path): folder receiving ``results.csv`` and ``losses.csv``.
            checkpoint_dir (Path): folder receiving trained weights, or None to
                discard them.
            wandb_run: active wandb run, or None to log to files only.
        """
        self.output_dir = output_dir
        self.checkpoint_dir = checkpoint_dir
        self.wandb_run = wandb_run
        output_dir.mkdir(parents=True, exist_ok=True)

    def _append(self, file_name, fields, row):
        path = self.output_dir / file_name
        is_new = not path.exists()
        # reopened for each row so that nothing is lost when a job hits its time limit
        with path.open('a', newline='') as file:
            writer = csv.DictWriter(file, fields)
            if is_new:
                writer.writeheader()
            writer.writerow(row)

    def log_result(self, config: Config, train_generator: str, test_generator: str,
                   metrics: dict, repeat: int = 0, noise_std=None, jpeg_quality=None):
        """Record one evaluation.

        Args:
            config: settings the model was trained with.
            train_generator: generator of the training images.
            test_generator: generator of the test images.
            metrics: output of `test_model`.
            repeat: index of the repetition, which offsets the seed.
            noise_std: noise added to the test images, if any.
            jpeg_quality: compression of the test images, if any.
        """
        row = {field: getattr(config, field) for field in RESULT_FIELDS if hasattr(config, field)}
        row.update(train_generator=train_generator, test_generator=test_generator,
                   repeat=repeat, seed=config.seed + repeat,
                   noise_std=noise_std, jpeg_quality=jpeg_quality, **metrics)
        self._append('results.csv', RESULT_FIELDS, row)
        if self.wandb_run:
            self.wandb_run.log(row)

    def log_losses(self, config: Config, train_generator: str, losses: list):
        """Record the mean training loss of each epoch.

        Args:
            config: settings the model was trained with.
            train_generator: generator of the training images.
            losses: one value per epoch.
        """
        for epoch, loss in enumerate(losses):
            row = dict(experiment=config.experiment, train_generator=train_generator,
                       cosine_annealing=config.cosine_annealing, seed=config.seed,
                       epoch=epoch, loss=loss)
            self._append('losses.csv', LOSS_FIELDS, row)
            if self.wandb_run:
                self.wandb_run.log(row)

    def save_checkpoint(self, model: nn.Module, config: Config, generator: str, repeat: int):
        """Save the trained weights, if a checkpoint folder was given.

        Args:
            model: trained classifier.
            config: settings the model was trained with, saved next to the weights.
            generator: generator of the training images.
            repeat: index of the repetition.
        """
        if self.checkpoint_dir is None:
            return
        # the frozen encoder is left out: it can always be downloaded again
        weights = {name: tensor for name, tensor in model.state_dict().items()
                   if not name.startswith('encoder.')}
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        file_name = (f'{generator}_k{config.additional_tokens}_l{config.num_layers}'
                     f'_h{config.hidden_size}_r{repeat}.pt')
        torch.save({'config': asdict(config), 'weights': weights}, self.checkpoint_dir / file_name)


def get_device() -> torch.device:
    """Return the GPU when one is available, the CPU otherwise."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed: int):
    """Seed the Python, NumPy and PyTorch generators.

    Args:
        seed: value given to every generator.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dataloader(config: Config, generator: str, split: str, **degradation) -> DataLoader:
    """Build the dataloader of one split.

    Args:
        config: provides the image size, normalization, batch size and workers.
        generator: name of the generator.
        split: 'train' (shuffled) or 'test' (fixed order).
        degradation: `noise_std` or `jpeg_quality`, see `build_transform`.

    Returns:
        Loader of batches of shapes (B, 3, H, W) and (B,).
    """
    transform = build_transform(config.image_size, config.normalization, **degradation)
    dataset = load_tinygen_image(generator, split, transform)
    is_train = split == 'train'
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=is_train,
                      num_workers=config.num_workers, pin_memory=is_train)


def build_model(config: Config) -> CustomClassifier:
    """Instantiate the classifier described by `config`.

    Args:
        config: provides the encoder, the decoder size and the token count.

    Returns:
        Model on the CPU, with a randomly initialized decoder.
    """
    llama_config = LlamaConfig(num_hidden_layers=config.num_layers,
                               hidden_size=config.hidden_size)
    return CustomClassifier(llama_config, config.dinov2_name,
                            config.additional_tokens, config.use_adapter)


def train_model(config: Config, dataloader: DataLoader, repeat: int = 0, on_epoch_end=None):
    """Train a new model.

    Args:
        config: settings of the model and of the optimization.
        dataloader: training batches.
        repeat: index of the repetition; repetition r uses seed ``config.seed + r``.
        on_epoch_end: function called with (model, epoch) after each epoch, and once
            with epoch -1 before training.

    Returns:
        tuple: the trained model and the list of mean losses, one per epoch.
    """
    # seeding here makes each training independent of the ones run before it
    set_seed(config.seed + repeat)
    device = get_device()
    model = build_model(config).to(device)
    loss_fn = nn.CrossEntropyLoss()

    if config.cosine_annealing:
        optimizer = AdamW(model.parameters(), lr=config.learning_rate)
        # stepped after every batch, hence a period counted in batches
        scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs * len(dataloader))
    else:
        # the constant-rate baseline of the thesis was trained with adam, not adamw
        optimizer = Adam(model.parameters(), lr=config.learning_rate)
        scheduler = None

    print(f'training: {config.additional_tokens} additional tokens, '
          f'{config.num_layers} layers of size {config.hidden_size}, repeat {repeat}')
    if on_epoch_end:
        on_epoch_end(model, -1)

    losses = []
    for epoch in range(config.epochs):
        total_loss = 0.0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()
            total_loss += loss.item()
        losses.append(total_loss / len(dataloader))
        print(f'epoch {epoch}: mean loss {losses[-1]}')
        if on_epoch_end:
            on_epoch_end(model, epoch)
    return model, losses


@torch.no_grad()
def test_model(model: nn.Module, dataloader: DataLoader) -> dict:
    """Evaluate a model; generated images are the positive class.

    Args:
        model: classifier returning logits of shape (B, 2).
        dataloader: test batches.

    Returns:
        dict: accuracy, and precision, recall and F1 of the 'ai' class, in [0, 1].
    """
    model.eval()
    device = get_device()
    predictions, targets = [], []
    for images, labels in dataloader:
        predictions.append(model(images.to(device)).argmax(dim=1).cpu())
        targets.append(labels)
    predictions, targets = torch.cat(predictions).numpy(), torch.cat(targets).numpy()

    # zero_division=1: a model that never predicts 'ai' gets a precision of 1
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, labels=[AI_LABEL], average=None, zero_division=1)
    accuracy = accuracy_score(targets, predictions)
    print(f'accuracy: {accuracy}')
    print(classification_report(targets, predictions, target_names=CLASS_NAMES, zero_division=1))
    return dict(accuracy=accuracy, precision_ai=precision[0], recall_ai=recall[0], f1_ai=f1[0])


def _run_sweep(config: Config, variants: list, logger: RunLogger, on_trained):
    """Train each variant on each generator, `config.repeats` times.

    Args:
        config: provides the generators, the repetitions and the data settings.
        variants: list of `Config`, one per value of the swept quantity.
        logger: destination of the results.
        on_trained: function called with (model, variant, generator, repeat).
    """
    for generator in config.generators:
        train_loader = make_dataloader(config, generator, 'train')
        for variant in variants:
            for repeat in range(config.repeats):
                model, losses = train_model(variant, train_loader, repeat)
                logger.log_losses(replace(variant, seed=variant.seed + repeat), generator, losses)
                logger.save_checkpoint(model, variant, generator, repeat)
                on_trained(model, variant, generator, repeat)


def _same_generator_evaluation(config: Config, logger: RunLogger):
    """Return a callback testing a model on the generator it was trained on."""
    def evaluate(model, variant, generator, repeat):
        metrics = test_model(model, make_dataloader(config, generator, 'test'))
        logger.log_result(variant, generator, generator, metrics, repeat)
    return evaluate


def run_tokens(config: Config, logger: RunLogger):
    """Vary the number of additional tokens."""
    variants = [replace(config, additional_tokens=k) for k in config.additional_tokens_grid]
    _run_sweep(config, variants, logger, _same_generator_evaluation(config, logger))


def run_num_layers(config: Config, logger: RunLogger):
    """Vary the number of LLaMA layers."""
    variants = [replace(config, num_layers=n) for n in config.num_layers_grid]
    _run_sweep(config, variants, logger, _same_generator_evaluation(config, logger))


def run_hidden_size(config: Config, logger: RunLogger):
    """Vary the LLaMA width, with a number of epochs adapted to each width."""
    variants = [replace(config, hidden_size=size, epochs=epochs)
                for size, epochs in zip(config.hidden_size_grid, config.epochs_grid)]
    _run_sweep(config, variants, logger, _same_generator_evaluation(config, logger))


def run_cross_generator(config: Config, logger: RunLogger):
    """Train on one generator and test on all of them, for each token count."""
    def evaluate(model, variant, generator, repeat):
        for test_generator in GENERATORS:
            print(f'{generator} -> {test_generator}')
            metrics = test_model(model, make_dataloader(config, test_generator, 'test'))
            logger.log_result(variant, generator, test_generator, metrics, repeat)

    variants = [replace(config, additional_tokens=k) for k in config.additional_tokens_grid]
    _run_sweep(config, variants, logger, evaluate)


def run_degradation(config: Config, logger: RunLogger):
    """Train on clean images, then test on noisy or compressed ones."""
    levels = ([{'noise_std': std} for std in config.noise_std_grid]
              + [{'jpeg_quality': quality} for quality in config.jpeg_quality_grid])

    def evaluate(model, variant, generator, repeat):
        for level in levels:
            print(f'{generator}: {level}')
            metrics = test_model(model, make_dataloader(config, generator, 'test', **level))
            logger.log_result(variant, generator, generator, metrics, repeat, **level)

    _run_sweep(config, [config], logger, evaluate)


def run_lr_schedule(config: Config, logger: RunLogger):
    """Compare a constant learning rate with cosine annealing."""
    variants = [replace(config, cosine_annealing=value) for value in (False, True)]
    _run_sweep(config, variants, logger, _same_generator_evaluation(config, logger))


def run_tsne(config: Config, logger: RunLogger):
    """Plot the t-SNE projection of the last token while the model trains."""
    device = get_device()
    for generator in config.generators:
        train_loader = make_dataloader(config, generator, 'train')
        plotted_loader = make_dataloader(config, generator, config.tsne_split)

        def plot(model, epoch):
            if epoch != -1 and epoch % config.tsne_every:
                return
            embeddings, labels = [], []
            with torch.no_grad():
                for images, batch_labels in plotted_loader:
                    embeddings.append(model.embed(images.to(device)).cpu())
                    labels.append(batch_labels)
            name = 'before training' if epoch == -1 else f'epoch {epoch}'
            plot_token_tsne(torch.cat(embeddings).numpy(), torch.cat(labels).numpy(),
                            f'{generator}, {config.tsne_split} images, {name}',
                            logger.output_dir / f'tsne_{generator}_{config.tsne_split}_{epoch}.pdf')

        _, losses = train_model(config, train_loader, on_epoch_end=plot)
        logger.log_losses(config, generator, losses)


EXPERIMENTS = {
    'tokens': run_tokens,
    'num_layers': run_num_layers,
    'hidden_size': run_hidden_size,
    'cross_generator': run_cross_generator,
    'gaussian_noise': run_degradation,
    'jpeg': run_degradation,
    'lr_schedule': run_lr_schedule,
    'tsne': run_tsne,
}
