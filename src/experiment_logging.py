"""Export completed CSV histories to TensorBoard without loading or training models."""

import csv
import hashlib
import importlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .comparison import find_completed_run
from .models import EXPERIMENTS

SCALAR_COLUMNS = {
    'loss/train': 'train_loss', 'loss/validation': 'val_loss',
    'dice/train': 'train_dice', 'dice/validation': 'val_dice',
    'iou/train': 'train_iou', 'iou/validation': 'val_iou',
    'learning_rate': 'learning_rate',
}


def _summary_writer():
    try:
        return importlib.import_module('torch.utils.tensorboard').SummaryWriter
    except ImportError as error:
        raise RuntimeError('TensorBoard is missing. Run: python -m pip install -r requirements-training.txt') from error


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_tensorboard(project_root, models=EXPERIMENTS, output_dir='logs/tensorboard', *, runs=None):
    """Explicit CSV replay; event timestamps represent export time, not past training.

    Repeated exports of unchanged input are skipped to avoid duplicate curves.
    Only full completed runs matching the committed split checksums are selected.
    """
    root = Path(project_root).resolve()
    destination = (root / output_dir).resolve()
    if not destination.is_relative_to(root):
        raise ValueError('TensorBoard output must stay inside the repository')
    exports = []
    selected = ([(model, find_completed_run(root, model)) for model in models] if runs is None
                else [(model, find_completed_run(root, model, run_dir=directory)) for model, directory in runs])
    for model, directory in selected:
        if directory is None:
            continue
        metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        with (directory / 'history.csv').open(encoding='utf-8-sig', newline='') as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(row['epoch']) for row in history]
        if not history or len(history) != metadata['epochs_completed'] or epochs != list(range(1, len(history) + 1)):
            raise ValueError(f'Incomplete or unordered history: {directory}')
        if any(not math.isfinite(float(row[column])) for row in history for column in SCALAR_COLUMNS.values()):
            raise ValueError(f'Nonfinite scalar in history: {directory}')
        log_dir = destination / model / directory.name
        receipt_path = log_dir / 'export_manifest.json'
        inputs = {name: _digest(directory / name) for name in ('history.csv', 'metadata.json', 'config.yaml')}
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            if (receipt.get('inputs_sha256') == inputs and receipt.get('event_files_sha256')
                    and all((log_dir / name).is_file() and _digest(log_dir / name) == value
                            for name, value in receipt['event_files_sha256'].items())):
                exports.append({'model': model, 'run_dir': directory, 'log_dir': log_dir, 'cached': True})
                continue
            raise FileExistsError(f'Export inputs or events changed; choose a new output_dir: {log_dir}')
        if log_dir.exists() and any(log_dir.iterdir()):
            raise FileExistsError(f'Incomplete export; choose a new output_dir: {log_dir}')
        writer_class = _summary_writer()  # Validate the optional dependency before creating outputs.
        log_dir.mkdir(parents=True, exist_ok=True)
        with writer_class(log_dir=str(log_dir), filename_suffix='.history_export') as writer:
            writer.add_text('provenance', json.dumps({
                'run_id': directory.name, 'origin': 'completed_history.csv',
                'split_sha256': metadata['split_sha256'],
                'note': 'Replayed scalars; event timestamps are export time, not original training time.'}, indent=2))
            for row in history:
                for tag, column in SCALAR_COLUMNS.items():
                    writer.add_scalar(tag, float(row[column]), global_step=int(row['epoch']))
            writer.flush()
        events = {p.name: _digest(p) for p in log_dir.glob('events.out.tfevents.*')}
        if not events:
            raise RuntimeError(f'No TensorBoard event file produced: {log_dir}')
        receipt_path.write_text(json.dumps({
            'origin': 'completed_history.csv', 'exported_at_utc': datetime.now(timezone.utc).isoformat(),
            'run_id': directory.name, 'epochs': len(history), 'inputs_sha256': inputs,
            'event_files_sha256': events}, indent=2) + '\n', encoding='utf-8')
        exports.append({'model': model, 'run_dir': directory, 'log_dir': log_dir, 'cached': False})
    return exports


def export_final_tensorboard(project_root, config_path='configs/final_evaluation.yaml',
                             output_dir='logs/tensorboard'):
    """Export every model/seed selected by the frozen final protocol, or fail if missing."""
    from .evaluation_protocol import load_protocol, planned_pairs, select_run

    root = Path(project_root).resolve()
    lock = load_protocol(root, config_path)
    runs = []
    for model, seed in planned_pairs(lock):
        directory, _ = select_run(root, lock, model, seed)
        if directory is None:
            raise FileNotFoundError(f'Missing final training run: {model}/seed{seed}')
        runs.append((model, directory))
    return export_tensorboard(root, output_dir=output_dir, runs=runs)
