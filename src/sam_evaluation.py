"""Paired original-resolution S1/S2 inference; no training or split generation."""

import copy
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

from .datasets.audit import current_review_status, source_content_digest
from .datasets.common import SPLIT_DEFINITIONS, file_sha256, read_split_ids, save_csv
from .metrics import binary_metrics
from .models.sam import CHECKPOINT_SHA256, CHECKPOINT_URL, SOURCE_REVISION, FrozenSAM
from .sam_prompts import BOX_RULE, POINT_RULE, oracle_prompts
from .training import select_device
from .utils import load_config, seed_everything

STRATEGIES = ('S1', 'S2')
METRICS = ('dice', 'iou', 'precision', 'recall')
PROMPT_COLUMNS = ('split', 'image_id', 'height', 'width', 'status', 'point_x', 'point_y',
                  'box_xmin', 'box_ymin', 'box_xmax', 'box_ymax')
SCORE_COLUMNS = ('strategy', 'split', 'image_id', 'status', *METRICS, 'candidate_index',
                 'predicted_quality', 'candidate_qualities', 'embedding_seconds',
                 'prompt_seconds', 'mask_path', 'mask_sha256')


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def protocol(config):
    """Reject settings that would silently change the specified S1/S2 experiment."""
    expected = {
        'model': {'type': 'vit_b', 'source_revision': SOURCE_REVISION,
                  'checkpoint_url': CHECKPOINT_URL, 'checkpoint_sha256': CHECKPOINT_SHA256},
        'data': {'mask_threshold': 127},
        'evaluation': {'multimask_output': True, 'mask_logit_threshold': 0.0,
                       'precision': 'float32', 'save_masks': True},
        'prompts': {'point': POINT_RULE, 'box': BOX_RULE, 'empty_target': 'not_applicable'},
    }
    for section, values in expected.items():
        for key, value in values.items():
            if config.get(section, {}).get(key) != value:
                raise ValueError(f'SAM protocol requires {section}.{key} = {value!r}')
    if config.get('selection') != 'predicted_quality_argmax_first_tie':
        raise ValueError('Candidate selection must use predicted quality only')
    return {**expected, 'selection': config['selection'], 'oracle_prompts': True,
            'coordinate_system': 'original_image_zero_based_pixel_centers',
            'aggregation': 'per_image_macro_mean_on_nonempty_GT',
            'mask_threshold_operator': '>', 'protocol_version': 1}


def protocol_digest(config):
    return sha256(json.dumps(protocol(config), sort_keys=True).encode()).hexdigest()


def evaluation_inputs(project_root, config, splits=None, *, final_evaluation=False, limit=None):
    """Read frozen IDs, verify review receipt and source bytes before inference."""
    root = Path(project_root).resolve()
    requested = list(splits if splits is not None else config['evaluation']['splits'])
    if not requested or len(set(requested)) != len(requested) or set(requested) - {'val', 'test', 'external'}:
        raise ValueError('Choose unique splits from val, test, external')
    if set(requested) - {'val'} and not final_evaluation:
        raise ValueError('Test/external are reserved for step 9; explicitly set final_evaluation=True after locking the protocol')
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError('limit must be a positive diagnostic sample count')
    split_dir = root / config['data']['split_dir']
    review = current_review_status(root, split_dir)
    if not review['ready_for_final_reporting']:
        raise RuntimeError('The frozen split audit is not ready; run notebook 02 and resolve its findings first')
    manifest_path = root / 'data/dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    samples, counts = [], {}
    for split in requested:
        dataset, extension, filename = SPLIT_DEFINITIONS[split]
        ids = read_split_ids(split_dir / filename, extension)
        counts[split] = {'available': len(ids), 'selected': len(ids[:limit])}
        checksums = manifest['datasets'][dataset]['files_sha256']
        for stem in ids[:limit]:
            paths = {kind: root / 'data' / dataset / kind / f'{stem}{extension}' for kind in ('images', 'masks')}
            for kind, path in paths.items():
                key = f'{kind}/{stem}{extension}'
                if not path.is_file() or file_sha256(path) != checksums.get(key):
                    raise ValueError(f'Missing or modified source file: {dataset}/{key}')
            samples.append({'split': split, 'image_id': f'{dataset}/{stem}{extension}', **paths})
    provenance = {'split_sha256': {spec[2]: file_sha256(split_dir / spec[2]) for spec in SPLIT_DEFINITIONS.values()},
                  'source_manifest_sha256': file_sha256(manifest_path),
                  'source_content_sha256': source_content_digest(manifest), 'review': review,
                  'split_counts': counts, 'splits': requested}
    return samples, provenance


def read_original(sample):
    with Image.open(sample['images']) as source:
        rgb = np.array(source.convert('RGB'), dtype=np.uint8)
    with Image.open(sample['masks']) as source:
        target = np.array(source.convert('L')) > 127
    if rgb.shape[:2] != target.shape:
        raise ValueError(f'Image/mask dimensions differ: {sample["image_id"]}')
    return rgb, target


def summarize(rows, splits):
    summary = []
    for split in splits:
        for strategy in STRATEGIES:
            group = [r for r in rows if r['split'] == split and r['strategy'] == strategy]
            valid = [r for r in group if r['status'] == 'evaluated']
            summary.append({'split': split, 'strategy': strategy, 'total': len(group),
                'evaluated': len(valid), 'empty_gt_skipped': len(group) - len(valid),
                **{name: float(np.mean([float(r[name]) for r in valid])) if valid else None for name in METRICS},
                'median_dice': float(np.median([float(r['dice']) for r in valid])) if valid else None})
    return summary


def _synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def run_sam_evaluation(project_root, config_path='configs/sam.yaml', *, splits=None,
                       device=None, download=False, limit=None, final_evaluation=False, progress=True):
    """Evaluate both prompts using one embedding per image; each call creates a run.

    Ground truth supplies only the predefined prompt. Actual Dice/IoU are computed
    after candidate selection and never enter SAM or candidate selection.
    ``limit`` creates a diagnostic run, excluded from the main results selector.
    """
    root = Path(project_root).resolve()
    config = copy.deepcopy(load_config(root / config_path))
    rules = protocol(config)
    samples, inputs = evaluation_inputs(root, config, splits, final_evaluation=final_evaluation, limit=limit)
    selected_device = select_device(device or config['evaluation']['device'])
    seed_everything(config['seed'])
    np.random.seed(config['seed'])
    model = FrozenSAM(root / config['model']['checkpoint'], selected_device, download=download)
    if selected_device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(selected_device)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:6]
    directory = root / 'results/SAM' / run_id
    directory.mkdir(parents=True, exist_ok=False)
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'numpy', 'scipy', 'Pillow')}
    code_paths = ('src/models/sam.py', 'src/sam_prompts.py', 'src/sam_evaluation.py', 'src/metrics.py')
    metadata = {'run_id': run_id, 'status': 'running', 'mode': 'diagnostic' if limit is not None else 'full',
        'protocol': rules, 'protocol_sha256': protocol_digest(config), **inputs,
        'seed': config['seed'], 'device': str(selected_device), 'python': platform.python_version(),
        'versions': versions, 'model': model.provenance,
        'code_sha256': {p: file_sha256(root / p) for p in code_paths if (root / p).is_file()},
        'gpu': torch.cuda.get_device_name(selected_device) if selected_device.type == 'cuda' else None}
    _json(directory / 'config.json', config)
    _json(directory / 'metadata.json', metadata)
    prompts, scores = [], []
    started = time.perf_counter()
    try:
        for index, sample in enumerate(samples, 1):
            rgb, target = read_original(sample)
            prompt = oracle_prompts(target)
            status = 'evaluated' if prompt is not None else 'empty_gt_not_applicable'
            point, box = (prompt['point'], prompt['box']) if prompt is not None else (['', ''], [''] * 4)
            prompts.append(dict(zip(PROMPT_COLUMNS, [sample['split'], sample['image_id'], *target.shape,
                                                      status, *point, *box])))
            embedding_seconds = 0.0
            if prompt is not None:
                _synchronize(selected_device)
                before = time.perf_counter()
                model.set_image(rgb)
                _synchronize(selected_device)
                embedding_seconds = time.perf_counter() - before
            for strategy in STRATEGIES:
                row = {'strategy': strategy, 'split': sample['split'], 'image_id': sample['image_id'],
                       'status': status, 'embedding_seconds': embedding_seconds}
                if prompt is not None:
                    before = time.perf_counter()
                    predicted, candidate = model.predict(prompt, strategy)
                    _synchronize(selected_device)
                    seconds = time.perf_counter() - before
                    if predicted.shape != target.shape or predicted.dtype != np.bool_:
                        raise ValueError('SAM must return a binary prediction at original resolution')
                    metrics = binary_metrics(torch.from_numpy(predicted), torch.from_numpy(target), from_logits=False)
                    relative = Path('masks') / strategy / sample['split'] / (Path(sample['image_id']).stem + '.png')
                    destination = directory / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(predicted.astype(np.uint8) * 255).save(destination)
                    row.update({name: float(metrics[name].item()) for name in METRICS})
                    row.update(candidate_index=candidate['candidate_index'], predicted_quality=candidate['predicted_quality'],
                               candidate_qualities=json.dumps(candidate['candidate_qualities']), prompt_seconds=seconds,
                               mask_path=relative.as_posix(), mask_sha256=file_sha256(destination))
                scores.append(row)
            save_csv(directory / 'prompts.csv', PROMPT_COLUMNS, prompts)
            save_csv(directory / 'per_image_metrics.csv', SCORE_COLUMNS, scores)
            if progress:
                print(f'SAM {index}/{len(samples)} | {sample["split"]} | {sample["image_id"]} | {status}')
        summary = summarize(scores, inputs['splits'])
        _json(directory / 'summary.json', summary)
        metadata.update(status='complete', elapsed_seconds=time.perf_counter() - started,
            peak_cuda_memory_mb=torch.cuda.max_memory_allocated(selected_device) / 1024**2 if selected_device.type == 'cuda' else None,
            artifacts_sha256={name: file_sha256(directory / name) for name in ('config.json', 'prompts.csv', 'per_image_metrics.csv', 'summary.json')})
    except BaseException as error:
        metadata.update(status='failed', error=f'{type(error).__name__}: {error}', elapsed_seconds=time.perf_counter() - started)
        save_csv(directory / 'prompts.csv', PROMPT_COLUMNS, prompts)
        save_csv(directory / 'per_image_metrics.csv', SCORE_COLUMNS, scores)
        raise
    finally:
        _json(directory / 'metadata.json', metadata)
        del model
    return directory
