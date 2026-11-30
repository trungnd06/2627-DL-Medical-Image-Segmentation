"""Hình kiến trúc, learning curve và dự đoán; chỉ ghi file khi được gọi."""

from pathlib import Path
import csv
import json
import math

import torch
from PIL import Image, ImageDraw

from .datasets.preview import overlay
from .metrics import restore_original_logits
from .losses import LOSS_LABELS


def save_architecture(channels, path):
    canvas = Image.new('RGB', (1080, 390), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), 'M1 U-Net | DoubleConv = 2 x (Conv3x3 + ReLU) | no pretrained weights', fill='black')
    for index, width in enumerate(channels[:-1]):
        x, y = 20 + index * 210, 60 + index * 40
        draw.rectangle((x, y, x + 165, y + 35), fill='#dceaff', outline='navy')
        draw.text((x + 8, y + 10), f'Encoder {width} | /{2 ** index}', fill='black')
        draw.rectangle((x, y + 160, x + 165, y + 195), fill='#dcffdf', outline='green')
        draw.text((x + 8, y + 170), f'Decoder {width} | /{2 ** index}', fill='black')
        draw.line((x + 80, y + 35, x + 80, y + 160), fill='gray', width=2)
        draw.text((x + 85, y + 100), 'skip', fill='gray')
        if index < 3:
            draw.line((x + 165, y + 17, x + 210, y + 57), fill='navy', width=2)
            draw.line((x + 210, y + 217, x + 165, y + 177), fill='green', width=2)
    draw.rectangle((860, 190, 1060, 245), fill='#ffe5c8', outline='brown')
    draw.text((870, 207), f'Bottleneck {channels[-1]} | /16', fill='black')
    draw.line((815, 197, 860, 207), fill='navy', width=2)
    draw.line((860, 230, 815, 357), fill='green', width=2)
    draw.text((20, 355), 'RGB -> Encoder -> MaxPool x4 -> Bottleneck -> ConvTranspose2d + skip x4 -> Conv1x1 -> logits', fill='black')
    canvas.save(path)
    return Path(path)


def save_learning_curves(history, path, *, mode=None, loss_name='bce_dice'):
    """Save loss/Dice/IoU/LR panels without a GUI or changing training output."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    if not history:
        raise ValueError('History is empty; no completed epoch to plot')
    keys = ('epoch', 'train_loss', 'val_loss', 'train_dice', 'val_dice',
            'train_iou', 'val_iou', 'learning_rate')
    values = {key: [float(row[key]) for row in history] for key in keys}
    if not all(math.isfinite(v) for series in values.values() for v in series):
        raise ValueError('History must contain finite values')
    epochs = values['epoch']
    if any(e < 1 or not e.is_integer() for e in epochs) or any(a >= b for a, b in zip(epochs, epochs[1:])):
        raise ValueError('Epoch numbers must be increasing positive integers')
    best_index = max(range(len(history)), key=lambda i: values['val_dice'][i])
    best_epoch = epochs[best_index]
    figure = Figure(figsize=(12, 8), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    title = 'Segmentation learning curves'
    if mode == 'overfit':
        title += ' — overfit diagnostic (same training subset)'
    elif mode:
        title += f' — {mode}'
    figure.suptitle(title, fontsize=14)
    for axis, metric, label in zip(axes.flat, ('loss', 'dice', 'iou'),
                                   (f'Loss ({LOSS_LABELS[loss_name]})', 'Dice', 'IoU')):
        for split, color in (('train', '#1768ac'), ('val', '#e67700')):
            axis.plot(epochs, values[f'{split}_{metric}'], color=color, label=split, linewidth=1.5)
        axis.set_title(label)
        axis.set_ylabel(label.split(' (')[0])
        axis.axvline(best_epoch, color='gray', linestyle='--', linewidth=1,
                     label=f'Best Dice: epoch {int(best_epoch)}')
        axis.set_ylim(0, 1.02 if metric != 'loss' else max(1e-6, max(values['train_loss'] + values['val_loss']) * 1.08))
        axis.legend(fontsize=8)
    axis = axes[1, 1]
    axis.step(epochs, values['learning_rate'], where='post', color='#397d43', label='Learning rate')
    axis.set_title('Learning rate')
    axis.set_ylabel('LR')
    axis.set_ylim(bottom=0)
    axis.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    axis.legend(fontsize=8)
    for axis in axes.flat:
        axis.set_xlabel('Epoch')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_xlim(epochs[0] - 0.5, epochs[-1] + 0.5)
        axis.grid(alpha=0.25)
    figure.supxlabel('Train metrics: valid pixels at input size | Val metrics: original image size', fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    return path


def plot_run_history(run_dir):
    """Regenerate an image from an existing CSV, with no model/checkpoint loading.

    Works after a kernel restart, including a partially completed run. If training
    is currently writing the CSV, wait for the epoch log and retry on read errors.
    """
    run_dir = Path(run_dir)
    with (run_dir / 'history.csv').open(encoding='utf-8-sig', newline='') as source:
        history = list(csv.DictReader(source))
    metadata_path = run_dir / 'metadata.json'
    mode = json.loads(metadata_path.read_text(encoding='utf-8')).get('mode') if metadata_path.exists() else None
    from .utils import load_config
    config_path = run_dir / 'config.yaml'
    loss_name = load_config(config_path)['training'].get('loss', 'bce_dice') if config_path.exists() else 'bce_dice'
    return save_learning_curves(history, run_dir / 'learning_curves.png', mode=mode, loss_name=loss_name)


def _plot_validation_curves(runs, path, *, title, note):
    """Overlay completed histories without extending shorter runs."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    from .comparison import load_run_summary
    figure = Figure(figsize=(12, 8), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    figure.suptitle(title)
    metrics = (('val_loss', 'Validation loss'), ('val_dice', 'Validation Dice'),
               ('val_iou', 'Validation IoU'), ('learning_rate', 'Learning rate'))
    for directory, label, color in runs:
        summary = load_run_summary(directory)
        epochs = [int(row['epoch']) for row in summary['history']]
        for axis, (key, title) in zip(axes.flat, metrics):
            values = [float(row[key]) for row in summary['history']]
            axis.plot(epochs, values, color=color, label=label,
                      drawstyle='steps-post' if key == 'learning_rate' else 'default')
            if key != 'learning_rate':
                epoch = summary['metadata']['best_epoch']
                axis.scatter([epoch], [float(summary['best'][key])], color=color, marker='*', s=100, zorder=4)
            axis.set_title(title)
            axis.set_xlabel('Epoch')
            axis.set_ylim(bottom=0)
            if key in ('val_dice', 'val_iou'):
                axis.set_ylim(0, 1.02)
            if key == 'learning_rate':
                axis.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=.25)
    for axis in axes.flat:
        axis.legend()
    figure.supxlabel(note, fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    return path


def plot_ablation_curves(a1_dir, m2_dir):
    """Overlay recorded A1/M2 validation curves and learning-rate schedules."""
    return _plot_validation_curves(
        ((a1_dir, 'A1: random', '#1768ac'), (m2_dir, 'M2: ImageNet', '#e67700')),
        Path(a1_dir) / 'A1_M2_learning_curves.png',
        title='A1 vs M2 — validation and learning-rate schedules',
        note='Stars: each model checkpoint selected by validation Dice. Curves stop at recorded epochs.',
    )


def plot_architecture_curves(project_root, run_dirs, *, split_dir='splits'):
    """Overlay the three completed validation histories with shared controls."""
    from .model_analysis import architecture_runs
    directories, _ = architecture_runs(project_root, run_dirs, split_dir)
    path = Path(project_root) / 'results/figures/M1_M2_M3_learning_curves.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    return _plot_validation_curves(
        [(directories[name], name, color) for name, color in
         (('M1', '#1768ac'), ('M2', '#e67700'), ('M3', '#397d43'))], path,
        title='M1 / M2 / M3 — validation and learning-rate schedules',
        note='Stars: best checkpoint by validation Dice. Each curve ends at its recorded final epoch.')


def save_segformer_architecture(path):
    """Schematic of the actual B0 encoder and 256-channel MLP decode head."""
    canvas = Image.new('RGB', (1100, 380), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 12), 'M3 SegFormer-B0 | MiT-B0 ImageNet encoder + new binary decode head | input 256 x 256', fill='black')
    for index, (channels, size) in enumerate(((32, 64), (64, 32), (160, 16), (256, 8))):
        x = 20 + index * 265
        draw.rectangle((x, 55, x + 235, 115), fill='#dceaff', outline='navy')
        draw.text((x + 10, 65), f'Stage {index+1}: {channels} x {size} x {size}', fill='black')
        draw.text((x + 10, 85), 'Overlap patch + 2 Transformer blocks', fill='black')
        if index < 3:
            draw.line((x+235, 85, x+265, 85), fill='navy', width=2)
        draw.line((x+117, 115, x+117, 160), fill='gray', width=2)
        draw.rectangle((x, 160, x + 235, 205), fill='#dcffdf', outline='green')
        draw.text((x + 10, 170), 'Linear project -> 256 channels', fill='black')
        draw.text((x + 10, 185), 'Bilinear -> 64 x 64', fill='black')
        draw.line((x+117, 205, 540, 250), fill='green', width=2)
    draw.rectangle((205, 250, 890, 290), fill='#ffe5c8', outline='brown')
    draw.text((220, 260), 'Concat (1024) -> Conv1x1 (256) + BatchNorm + ReLU -> Dropout 0.1 -> Conv1x1 (1)', fill='black')
    draw.text((205, 325), '1 x 64 x 64 logits -> bilinear (align_corners=False) -> 1 x 256 x 256 logits', fill='black')
    draw.text((205, 350), 'Masked BCE + Dice | no sigmoid inside model | fine-tune encoder and decode head', fill='black')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


@torch.no_grad()
def save_architecture_predictions(project_root, run_dirs, image_ids, *, split_dir='splits', device='cpu'):
    """Same original validation images for all models, loaded sequentially offline."""
    from .model_analysis import architecture_runs
    directories, summaries = architecture_runs(project_root, run_dirs, split_dir)
    path = Path(project_root) / 'results/figures/M1_M2_M3_validation_examples.png'
    return _save_comparison_predictions(project_root, directories, summaries, image_ids, path,
                                        split_dir=split_dir, device=device)


@torch.no_grad()
def _save_comparison_predictions(project_root, directories, summaries, image_ids, path, *, split_dir, device):
    from .model_analysis import load_checkpoint_model
    from .datasets.dataset import create_dataloaders
    import copy
    config = copy.deepcopy(next(iter(summaries.values()))['config'])
    config['data']['split_dir'] = split_dir
    dataset = create_dataloaders(project_root, config)['val'].dataset
    positions = {f'{dataset.dataset_name}/{key}{dataset.extension}': i for i, key in enumerate(dataset.ids)}
    if not image_ids or len(image_ids) != len(set(image_ids)) or any(key not in positions for key in image_ids):
        raise ValueError('Choose unique IDs from the frozen validation split')
    samples = [dataset[positions[key]] for key in image_ids]
    width, height = 260, 230
    canvas = Image.new('RGB', ((2 + len(directories)) * width, 40 + len(samples) * height), 'white')
    draw = ImageDraw.Draw(canvas)
    labels = ['Original RGB', 'Ground truth'] + [f'{name} prediction' for name in directories]
    for column, label in enumerate(labels):
        draw.text((column * width + 8, 8), label, fill='black')

    def paste(panel, column, index):
        panel = panel.copy()
        panel.thumbnail((width - 12, height - 42), Image.Resampling.BILINEAR)
        canvas.paste(panel, (column * width + (width - panel.width) // 2, 72 + index * height))

    originals = []
    for index, sample in enumerate(samples):
        with Image.open(Path(project_root) / 'data' / sample['image_id'].split('/')[0] / 'images' /
                        sample['image_id'].split('/')[1]) as source:
            image = source.convert('RGB')
        originals.append(image)
        mask = sample['original_mask'][0].to(torch.uint8).mul(255)
        gt = Image.fromarray(mask.numpy(), mode='L')
        draw.text((6, 40 + index * height), sample['image_id'].split('/')[1], fill='black')
        paste(image, 0, index)
        paste(overlay(image, gt), 1, index)
    for column, name in enumerate(directories, start=2):
        model = load_checkpoint_model(directories[name], device)
        for index, sample in enumerate(samples):
            logits = model(sample['image'][None].to(device))
            native = restore_original_logits(logits, [sample['geometry']])[0]
            mask = native.sigmoid().ge(config['evaluation']['threshold'])[0, 0].cpu().to(torch.uint8).mul(255)
            paste(overlay(originals[index], Image.fromarray(mask.numpy(), mode='L')), column, index)
            draw.text((column * width + 8, 55 + index * height),
                      f"Dice: {summaries[name]['scores'][sample['image_id']]:.4f}", fill='black')
        del model
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path




@torch.no_grad()
def save_prediction_preview(model, dataset, device, path, threshold=0.5, count=4):
    """RGB, GT và dự đoán ở kích thước gốc. Dataset phải không augmentation."""
    model.eval()
    source_dataset = dataset
    while hasattr(source_dataset, 'dataset'):
        source_dataset = source_dataset.dataset
    count = min(count, len(dataset))
    canvas = Image.new('RGB', (960, 35 + count * 240), 'white')
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(('Original RGB', 'Ground truth overlay', 'Prediction overlay')):
        draw.text((col * 320 + 8, 8), title, fill='black')
    for index in range(count):
        sample = dataset[index]
        logits = model(sample['image'][None].to(device))
        native = restore_original_logits(logits, [sample['geometry']])[0]
        prediction = native.sigmoid().ge(threshold).cpu().to(torch.uint8).mul(255)[0, 0]
        predicted_mask = Image.frombytes('L', (prediction.shape[1], prediction.shape[0]),
                                         bytes(prediction.flatten().tolist()))
        mask = sample['original_mask'][0].to(torch.uint8).mul(255)
        gt = Image.frombytes('L', (mask.shape[1], mask.shape[0]), bytes(mask.flatten().tolist()))
        name, filename = sample['image_id'].split('/', 1)
        with Image.open(source_dataset.root / 'data' / name / 'images' / filename) as source:
            image = source.convert('RGB')
        draw.text((6, 35 + index * 240), filename, fill='black')
        for col, panel in enumerate((image, overlay(image, gt), overlay(image, predicted_mask))):
            panel = panel.copy()
            panel.thumbnail((308, 210), Image.Resampling.BILINEAR)
            canvas.paste(panel, (col * 320 + (320 - panel.width) // 2, 55 + index * 240))
    canvas.save(path)
    return Path(path)
