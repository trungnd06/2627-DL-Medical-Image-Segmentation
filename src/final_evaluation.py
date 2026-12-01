"""Offline test/external inference of validation-selected checkpoints."""

import json
import platform
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .datasets.common import SPLIT_DEFINITIONS, file_sha256, read_split_ids, save_csv
from .datasets.dataset import PolypDataset, collate_samples
from .datasets.transforms import SegmentationTransform
from .evaluation_protocol import load_protocol, planned_pairs, select_run, size_group, verified_pair, write_json, validate_comparisons
from .metrics import binary_metrics, restore_original_logits
from .models import build_model
from .sam_evaluation import run_sam_evaluation
from .sam_reporting import load_sam_run
from .training import select_device

METRICS = ('dice', 'iou', 'precision', 'recall')
COLUMNS = ('split', 'image_id', 'area_ratio', 'size_group', 'target_empty', 'prediction_empty',
           *METRICS, 'mask_path', 'mask_sha256')


def final_directory(root, lock):
    return Path(root) / 'results/final' / lock['lock_id']


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def load_final_result(root, lock, experiment, seed):
    """Verify cached metrics and masks before reusing completed inference."""
    import csv
    directory = final_directory(root, lock) / experiment / f'seed{seed}'
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete' or metadata['lock_id'] != lock['lock_id']:
        raise ValueError('Final inference is not complete or belongs to another protocol')
    if metadata['experiment'] != experiment or metadata['seed'] != seed:
        raise ValueError('Wrong final experiment/seed')
    if file_sha256(directory / 'per_image_metrics.csv') != metadata['metrics_sha256']:
        raise ValueError('Final per-image metrics changed')
    with (directory / 'per_image_metrics.csv').open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    expected = {(split, f'{SPLIT_DEFINITIONS[split][0]}/{stem}{SPLIT_DEFINITIONS[split][1]}')
                for split in lock['plan']['splits'] for stem in read_split_ids(
                    Path(root) / 'splits' / SPLIT_DEFINITIONS[split][2], SPLIT_DEFINITIONS[split][1])}
    keys = [(r['split'], r['image_id']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Final metrics do not cover exactly both evaluation splits')
    for row in rows:
        values = [float(row[k]) for k in METRICS]
        path = (directory / row['mask_path']).resolve()
        if (not np.isfinite(values).all() or not all(0 <= v <= 1 for v in values)
                or directory.resolve() not in path.parents or file_sha256(path) != row['mask_sha256']):
            raise ValueError('Invalid final metrics or changed prediction mask')
    return {'directory': directory, 'metadata': metadata, 'rows': rows}


def evaluate_checkpoint(root, lock, experiment, seed):
    root = Path(root).resolve()
    directory = final_directory(root, lock) / experiment / f'seed{seed}'
    if (directory / 'metadata.json').exists():
        previous = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if previous['status'] != 'failed':
            return load_final_result(root, lock, experiment, seed)
        # Preserve failed diagnostics, then retry in the canonical directory.
        archive = directory.with_name(directory.name + '_failed_' + uuid4().hex[:6])
        if directory.resolve().parent != archive.resolve().parent or directory.resolve().parent.parent != final_directory(root, lock).resolve():
            raise ValueError('Invalid final result directory')
        directory.rename(archive)
    run_dir, summary = select_run(root, lock, experiment, seed)
    if run_dir is None:
        return None
    checkpoint = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=True)
    if (checkpoint['epoch'] != summary['metadata']['best_epoch'] or checkpoint['mode'] != 'full'
            or checkpoint['config'] != summary['config']
            or checkpoint['metadata']['split_sha256'] != lock['data']['splits']):
        raise ValueError('Best checkpoint differs from validation-selected run/config/split')
    config = summary['config']
    device = select_device(lock['plan']['device'])
    # No pretrained download: restore the complete trained state only.
    model = build_model(config['model'], seed, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.requires_grad_(False).to(device=device, dtype=torch.float32).eval()
    del checkpoint
    data = config['data']
    transform = SegmentationTransform(size=tuple(data['image_size']), training=False, mask_threshold=data['mask_threshold'],
        mean=data['mean'], std=data['std'], resize_mode=data['resize_mode'], image_pad_value=data['image_pad_value'])
    manifest = json.loads((root / 'data/dataset_manifest.json').read_text(encoding='utf-8'))
    datasets = {}
    for split in lock['plan']['splits']:
        dataset = PolypDataset(root, split, transform, return_original_mask=True, split_dir='splits')
        for stem in dataset.ids:
            verified_pair(root, split, stem, manifest)
        datasets[split] = dataset
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {'status': 'running', 'lock_id': lock['lock_id'], 'experiment': experiment, 'seed': seed,
        'run_dir': run_dir.relative_to(root).as_posix(), 'checkpoint_sha256': file_sha256(run_dir / 'best.pt'),
        'selected_epoch': summary['metadata']['best_epoch'], 'validation': summary['averages'],
        'parameters': sum(p.numel() for p in model.parameters()), 'training_seconds': summary['metadata']['elapsed_seconds'],
        'training_hardware': summary['metadata'].get('hardware'), 'device': str(device),
        'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
        'torch': str(torch.__version__), 'python': platform.python_version(), 'precision': 'float32',
        'checkpoint_selection': 'earliest_maximum_validation_dice', 'threshold': 0.5}
    write_json(directory / 'metadata.json', metadata)
    rows = []
    _sync(device)
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            for split, dataset in datasets.items():
                loader = DataLoader(dataset, batch_size=lock['plan']['batch_size'], shuffle=False,
                    num_workers=lock['plan']['num_workers'], collate_fn=collate_samples)
                for batch in loader:
                    logits = model(batch['image'].to(device))
                    native = restore_original_logits(logits, batch['geometry'])
                    for index, restored in enumerate(native):
                        if not torch.isfinite(restored).all():
                            raise FloatingPointError('Nonfinite final logits')
                        target = batch['original_mask'][index].bool()
                        prediction = (restored[0].sigmoid() >= 0.5).cpu()
                        scores = binary_metrics(prediction, target, from_logits=False)
                        ratio = int(target.sum()) / target.numel()
                        image_id = batch['image_id'][index]
                        path = Path('masks') / split / (Path(image_id).stem + '.png')
                        destination = directory / path
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(prediction[0].numpy().astype(np.uint8) * 255).save(destination)
                        rows.append({'split': split, 'image_id': image_id, 'area_ratio': ratio,
                            'size_group': size_group(ratio, lock['size_thresholds']), 'target_empty': int(not target.any()),
                            'prediction_empty': int(not prediction.any()), **{k: float(scores[k].item()) for k in METRICS},
                            'mask_path': path.as_posix(), 'mask_sha256': file_sha256(destination)})
                    completed = sum(row['split'] == split for row in rows)
                    print(f'{experiment} seed {seed} | {split} {completed}/{len(dataset)}', flush=True)
        _sync(device)
        save_csv(directory / 'per_image_metrics.csv', COLUMNS, rows)
        metadata.update(status='complete', elapsed_seconds=time.perf_counter() - started,
            metrics_sha256=file_sha256(directory / 'per_image_metrics.csv'),
            peak_cuda_memory_mb=torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else None)
    except BaseException as error:
        save_csv(directory / 'partial_metrics.csv', COLUMNS, rows)
        metadata.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(directory / 'metadata.json', metadata)
        del model
    return load_final_result(root, lock, experiment, seed)


def evaluate_final(project_root, config_path='configs/final_evaluation.yaml', *, models=None):
    """Evaluate every available planned seed; missing training remains explicit."""
    root = Path(project_root).resolve()
    lock = load_protocol(root, config_path)
    choices = {pair: select_run(root, lock, *pair)[0] for pair in planned_pairs(lock)}
    validate_comparisons(root, lock, {pair: path for pair, path in choices.items() if path})
    evaluated, missing = [], []
    for name, seed in planned_pairs(lock):
        if models is not None and name not in models:
            continue
        result = evaluate_checkpoint(root, lock, name, seed)
        (evaluated if result else missing).append(f'{name}/{seed}')
    return {'evaluated': evaluated, 'missing_training': missing}


def evaluate_final_sam(project_root, config_path='configs/final_evaluation.yaml'):
    """Run S1/S2 once, independently of training seeds; reuse verified output."""
    root = Path(project_root).resolve()
    lock = load_protocol(root, config_path)
    receipt = final_directory(root, lock) / 'sam_selection.json'
    if receipt.exists():
        selection = json.loads(receipt.read_text(encoding='utf-8'))
        if selection['lock_id'] != lock['lock_id']:
            raise ValueError('SAM selection belongs to a different final protocol')
        result = load_sam_run(root, selection['run_dir'], lock['plan']['sam_config'])
        if result['metadata']['splits'] != lock['plan']['splits']:
            raise ValueError('SAM final split list differs from the lock')
        return result['directory']
    directory = run_sam_evaluation(root, lock['plan']['sam_config'], splits=lock['plan']['splits'],
        device=lock['plan']['device'], final_evaluation=True, download=False)
    write_json(receipt, {'lock_id': lock['lock_id'], 'run_dir': directory.relative_to(root).as_posix()})
    return directory
