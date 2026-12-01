"""Freeze final-evaluation settings before reading test predictions."""

import copy
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import quantiles

import numpy as np
from PIL import Image

from .comparison import find_completed_run, load_run_summary
from .datasets.audit import current_review_status, source_content_digest
from .datasets.common import SPLIT_DEFINITIONS, file_sha256, read_split_ids
from .sam_evaluation import protocol as sam_protocol
from .utils import load_config


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def semantic_config(config):
    """Seeds and machine/storage choices do not change the scientific setting."""
    result = copy.deepcopy({k: config[k] for k in ('model', 'data', 'training', 'evaluation', 'loader')})
    result['data']['split_dir'] = 'splits'
    result['training'].pop('device', None)
    result['model'].pop('local_files_only', None)
    return result


def data_identity(root):
    root = Path(root)
    review = current_review_status(root)
    if not review['ready_for_final_reporting']:
        raise ValueError('Finish the frozen split/review audit before final evaluation')
    manifest = json.loads((root / 'data/dataset_manifest.json').read_text(encoding='utf-8'))
    return {'splits': {v[2]: file_sha256(root / 'splits' / v[2]) for v in SPLIT_DEFINITIONS.values()},
            'source_content': source_content_digest(manifest),
            'review': file_sha256(root / 'splits/duplicate_review.csv')}


def verified_pair(root, split, stem, manifest):
    dataset, extension, _ = SPLIT_DEFINITIONS[split]
    paths = {}
    for kind in ('images', 'masks'):
        relative = f'{kind}/{stem}{extension}'
        path = Path(root) / 'data' / dataset / relative
        if file_sha256(path) != manifest['datasets'][dataset]['files_sha256'].get(relative):
            raise ValueError(f'Source bytes changed: {dataset}/{relative}')
        paths[kind] = path
    return paths


def train_size_thresholds(root):
    """Inclusive tertiles on nonempty original TRAIN masks only."""
    root = Path(root)
    manifest = json.loads((root / 'data/dataset_manifest.json').read_text(encoding='utf-8'))
    ratios = []
    for stem in read_split_ids(root / 'splits/kvasir_train.txt', '.jpg'):
        path = verified_pair(root, 'train', stem, manifest)['masks']
        with Image.open(path) as source:
            ratio = float((np.array(source.convert('L')) > 127).mean())
        if ratio > 0:
            ratios.append(ratio)
    if len(ratios) < 3:
        raise ValueError('Need at least three nonempty train masks for tertiles')
    return list(quantiles(ratios, n=3, method='inclusive'))


def size_group(ratio, thresholds):
    if ratio == 0:
        return 'empty'
    return 'small' if ratio <= thresholds[0] else 'medium' if ratio <= thresholds[1] else 'large'


def planned_pairs(lock):
    plan = lock['plan']
    return [(name, seed) for name in lock['configs']
            for seed in (plan['seeds'] if name in plan['repeat_models'] else [plan['single_seed']])]


def validate_comparisons(root, lock, runs):
    """Verify controls at each shared seed before spending time on test inference."""
    from .comparison import ablation_table
    from .loss_comparison import loss_runs
    from .model_analysis import architecture_runs
    for seed in lock['plan']['seeds']:
        for names, check in ((('M1', 'M2', 'M3'), 'architecture'),
                             (('A1', 'M2'), 'pretraining'), (('M2', 'L1', 'L2', 'L3'), 'loss')):
            if not all((name, seed) in runs for name in names):
                continue
            selected = {name: runs[name, seed] for name in names}
            if check == 'architecture':
                architecture_runs(root, selected)
            elif check == 'pretraining':
                ablation_table(selected['A1'], selected['M2'])
            else:
                loss_runs(root, run_dirs=selected)


def select_run(root, lock, experiment, seed):
    """Initial runs are pinned; new seeds use the earliest compatible full run."""
    root = Path(root).resolve()
    pinned = lock.get('initial_runs', {}).get(f'{experiment}/{seed}')
    paths = [root / pinned['path']] if pinned else sorted((root / 'results' / experiment).glob('*/metadata.json'))
    for path in paths:
        directory = path if pinned else path.parent
        metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('status') != 'complete' or metadata.get('mode') != 'full' or metadata.get('seed') != seed:
            continue
        if metadata.get('split_sha256') != lock['data']['splits']:
            continue
        if find_completed_run(root, experiment, run_dir=directory) is None:
            continue
        summary = load_run_summary(directory)
        config = summary['config']
        if semantic_config(config) != semantic_config(lock['configs'][experiment]):
            if pinned:
                raise ValueError(f'{experiment}/{seed}: pinned config changed')
            continue
        ids = {f'Kvasir-SEG/{stem}.jpg' for stem in read_split_ids(root / 'splits/kvasir_val.txt', '.jpg')}
        if set(summary['scores']) != ids or not metadata['review_status']['ready_for_final_reporting']:
            raise ValueError('Run has different validation IDs or provisional review status')
        if summary['metadata']['counts']['train'] != len(read_split_ids(root / 'splits/kvasir_train.txt', '.jpg')):
            raise ValueError('Training count differs from frozen split')
        if pinned:
            for name, value in pinned['sha256'].items():
                if file_sha256(directory / name) != value:
                    raise ValueError(f'Pinned training artifact changed: {name}')
        return directory, summary
    return None, None


def freeze_protocol(project_root, config_path='configs/final_evaluation.yaml'):
    """Explicit one-time lock. Existing locks are validated, never overwritten."""
    root = Path(project_root).resolve()
    plan = load_config(root / config_path)
    path = root / plan['lock_file']
    if path.exists():
        return load_protocol(root, config_path)
    if (not plan['seeds'] or len(set(plan['seeds'])) != len(plan['seeds'])
            or any(type(s) is not int for s in plan['seeds'])
            or plan['single_seed'] not in plan['seeds'] or plan['example_seed'] != plan['single_seed']
            or set(plan['repeat_models']) - set(plan['experiments'])
            or plan['splits'] != ['test', 'external'] or plan['precision'] != 'float32'):
        raise ValueError('Invalid final evaluation plan')
    configs = {name: load_config(root / filename) for name, filename in plan['experiments'].items()}
    if set(configs) != {'M1', 'M2', 'M3', 'A1', 'L1', 'L2', 'L3'}:
        raise ValueError('Step 9 requires all seven trained configurations')
    for config in configs.values():
        if (config['evaluation'] != {'threshold': 0.5, 'original_resolution': True}
                or config['training']['checkpoint_metric'] != 'val_dice'):
            raise ValueError('Final protocol requires original resolution, threshold 0.5 and val_dice checkpoint selection')
    lock = {'version': 1, 'plan': plan, 'configs': configs, 'data': data_identity(root),
            'size_thresholds': train_size_thresholds(root),
            'sam_protocol': sam_protocol(load_config(root / plan['sam_config'])), 'initial_runs': {}}
    # Pick existing runs before looking at any test scores; retain their exact bytes.
    selected = {}
    for name, seed in planned_pairs(lock):
        directory, _ = select_run(root, lock, name, seed)
        if directory:
            selected[name, seed] = directory
            lock['initial_runs'][f'{name}/{seed}'] = {'path': directory.relative_to(root).as_posix(),
                'sha256': {f: file_sha256(directory / f) for f in
                           ('best.pt', 'config.yaml', 'metadata.json', 'history.csv', 'best_val_metrics.csv')}}
    validate_comparisons(root, lock, selected)
    code = ('src/metrics.py', 'src/datasets/transforms.py', 'src/datasets/dataset.py',
            'src/models/unet.py', 'src/models/pretrained_unet.py', 'src/models/segformer.py',
            'src/models/sam.py', 'src/models/__init__.py', 'src/sam_prompts.py', 'src/sam_evaluation.py',
            'src/final_evaluation.py', 'src/evaluation_protocol.py', 'src/training.py', 'src/engine.py',
            'src/losses.py', 'src/utils.py')
    lock['inference_code'] = {name: file_sha256(root / name) for name in code}
    lock['locked_at_utc'] = datetime.now(timezone.utc).isoformat()
    lock['lock_id'] = digest(lock)
    write_json(path, lock)
    return lock


def load_protocol(project_root, config_path='configs/final_evaluation.yaml'):
    root = Path(project_root).resolve()
    plan = load_config(root / config_path)
    lock = json.loads((root / plan['lock_file']).read_text(encoding='utf-8'))
    payload = {k: v for k, v in lock.items() if k != 'lock_id'}
    if lock['lock_id'] != digest(payload) or plan != lock['plan'] or data_identity(root) != lock['data']:
        raise ValueError('Locked plan or data changed; do not overwrite a lock after viewing test results')
    if any(load_config(root / filename) != lock['configs'][name] for name, filename in plan['experiments'].items()):
        raise ValueError('Training configuration changed after final protocol lock')
    if sam_protocol(load_config(root / plan['sam_config'])) != lock['sam_protocol']:
        raise ValueError('SAM prompt protocol changed after lock')
    if any(file_sha256(root / name) != value for name, value in lock['inference_code'].items()):
        raise ValueError('Inference implementation changed after protocol lock')
    return lock


def training_plan(project_root, lock):
    rows = []
    for name, seed in planned_pairs(lock):
        directory, _ = select_run(project_root, lock, name, seed)
        rows.append({'model': name, 'seed': seed, 'status': 'ready' if directory else 'needs_training',
                     'run_dir': directory.relative_to(Path(project_root).resolve()).as_posix() if directory else None})
    return rows


def train_missing_seeds(project_root, *, config_path='configs/final_evaluation.yaml', models=None):
    """Explicit expensive action: reuse seed 42, train only missing planned pairs."""
    from .training import run_training
    import yaml
    root = Path(project_root).resolve()
    lock = load_protocol(root, config_path)
    for row in training_plan(root, lock):
        if row['status'] == 'ready' or (models is not None and row['model'] not in models):
            continue
        config = copy.deepcopy(lock['configs'][row['model']])
        config['seed'] = row['seed']
        path = root / 'results/final' / lock['lock_id'] / 'training_configs' / f'{row["model"]}_{row["seed"]}.yaml'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        run_training(root, path, mode='full', progress=False)
    return training_plan(root, lock)
