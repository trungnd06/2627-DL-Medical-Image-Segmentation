"""Compare completed validation runs without loading models or test data."""
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from .utils import load_config
from statistics import mean, median
from .models import EXPERIMENTS, experiment_id as model_experiment_id


def common_run_settings(config, *, exclude_training=()):
    """Compare semantic settings; frozen split hashes identify data, not paths."""
    return {**{key: config[key] for key in ('seed', 'loader', 'evaluation')},
            'data': {key: value for key, value in config['data'].items() if key != 'split_dir'},
            'training': {key: value for key, value in config['training'].items()
                         if key not in exclude_training}}


def find_completed_run(project_root, experiment, *, split_dir='splits', run_dir=None, seed=None):
    """Select a completed run by frozen split checksums, independent of storage location."""
    root = Path(project_root).resolve()
    if experiment not in EXPERIMENTS:
        raise ValueError(f'Expected one of {EXPERIMENTS}')
    split_dir = split_dir or 'splits'
    filenames = ('kvasir_train.txt', 'kvasir_val.txt', 'kvasir_test.txt', 'clinicdb_external.txt')
    expected_hashes = {name: sha256((root / split_dir / name).read_bytes()).hexdigest() for name in filenames}

    def matches(directory):
        metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('mode') != 'full' or metadata.get('status') != 'complete':
            return False
        config = load_config(directory / 'config.yaml')
        actual_experiment = model_experiment_id(config['model'], config.get('training', {}).get('loss', 'bce_dice'))
        return (actual_experiment == experiment
                and (seed is None or config['seed'] == metadata.get('seed') == seed)
                and metadata.get('experiment_id') in (None, experiment)
                and metadata.get('split_sha256') == expected_hashes)

    if run_dir is not None:
        directory = (root / Path(run_dir)).resolve()
        if directory.parent != root / 'results' / experiment:
            raise ValueError(f'Expected a run under results/{experiment}: {directory}')
        if not matches(directory):
            raise ValueError(f'Expected a completed {experiment} full run matching the frozen split checksums: {directory}')
        return directory

    for metadata_path in sorted((root / 'results' / experiment).glob('*/metadata.json'), reverse=True):
        if matches(metadata_path.parent):
            return metadata_path.parent
    return None


def find_validation_run(project_root, experiment, *, split_dir='splits', run_dir=None):
    """Keep validation views on the locked reference, without requiring weights."""
    root = Path(project_root).resolve()
    if run_dir is not None:
        return find_completed_run(root, experiment, split_dir=split_dir, run_dir=run_dir)
    lock_path = root / 'configs/evaluation_lock.json'
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding='utf-8'))
        payload = {key: value for key, value in lock.items() if key != 'lock_id'}
        if lock['lock_id'] != sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest():
            raise ValueError('Validation reference lock checksum changed')
        seed = lock['plan']['single_seed']
        pinned = lock['initial_runs'].get(f'{experiment}/{seed}')
        if pinned is not None:
            directory = root / pinned['path']
            for name in ('config.yaml', 'metadata.json', 'history.csv', 'best_val_metrics.csv'):
                path = directory / name
                if not path.is_file():
                    raise FileNotFoundError(f'Missing locked validation artifact: {path}. Restore results.zip from the Release.')
                if sha256(path.read_bytes()).hexdigest() != pinned['sha256'][name]:
                    raise ValueError(f'Locked validation artifact changed: {path}')
            return find_completed_run(root, experiment, split_dir=split_dir, run_dir=directory, seed=seed)
    else:
        seed = 42
    return find_completed_run(root, experiment, split_dir=split_dir, seed=seed)


def select_completed_runs(project_root, experiments, *, run_dirs=None, split_dir='splits'):
    """Resolve explicit selections, or the reference validation run for each model."""
    choices = run_dirs or {}
    return {name: find_validation_run(project_root, name, split_dir=split_dir, run_dir=choices.get(name))
            for name in experiments}


def load_run_summary(run_dir):
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('mode') != 'full' or metadata.get('status') != 'complete':
        raise ValueError(f'Expected a completed full run: {run_dir}')
    with (run_dir / 'best_val_metrics.csv').open(encoding='utf-8-sig') as source:
        rows = list(csv.DictReader(source))
    metrics = [key for key in ('dice', 'iou', 'precision', 'recall')
               if rows and all(key in row for row in rows)]
    if not {'dice', 'iou'} <= set(metrics):
        raise ValueError('Per-image metrics require Dice and IoU')
    per_image = {row['image_id']: {key: float(row[key]) for key in metrics} for row in rows}
    if len(per_image) != len(rows) or not per_image or any(not key for key in per_image):
        raise ValueError('Per-image metrics must be nonempty with unique image IDs')
    if any(not math.isfinite(value) or not 0 <= value <= 1
           for scores in per_image.values() for value in scores.values()):
        raise ValueError('Per-image metrics must be finite and in [0,1]')
    if len(rows) != metadata['counts']['val']:
        raise ValueError('Per-image metric count differs from recorded validation count')
    averages = {key: mean(scores[key] for scores in per_image.values()) for key in metrics}
    with (run_dir / 'history.csv').open(encoding='utf-8-sig') as source:
        history = list(csv.DictReader(source))
    epochs = [int(row['epoch']) for row in history]
    if epochs != list(range(1, metadata['epochs_completed'] + 1)):
        raise ValueError('History must contain every completed epoch exactly once')
    best_epoch = metadata['best_epoch']
    if best_epoch not in epochs:
        raise ValueError('Best epoch is absent from history')
    best = history[best_epoch - 1]
    if (not math.isfinite(metadata['best_dice']) or abs(averages['dice'] - metadata['best_dice']) > 1e-6
            or any(not math.isfinite(float(best[f'val_{key}']))
                   or abs(averages[key] - float(best[f'val_{key}'])) > 1e-6
                   for key in metrics if f'val_{key}' in best)):
        raise ValueError('Per-image metrics disagree with best epoch history/metadata')
    if all('val_dice' in row for row in history):
        values = [float(row['val_dice']) for row in history]
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
            raise ValueError('Validation Dice history must be finite and in [0,1]')
        if values.index(max(values)) + 1 != best_epoch:
            raise ValueError('Best epoch must be the earliest maximum validation Dice')
    scores = {key: values['dice'] for key, values in per_image.items()}
    return {'metadata': metadata, 'config': load_config(run_dir / 'config.yaml'),
            'per_image': per_image, 'averages': averages,
            'scores': scores, 'history': history, 'best': best,
            **averages,
            'median': median(scores.values()), 'low': sum(v < .5 for v in scores.values()),
            'high': sum(v >= .9 for v in scores.values())}


def run_metrics_table(run_dir):
    """Summarize a recorded checkpoint without constructing a model."""
    summary = load_run_summary(run_dir)
    metadata, best = summary['metadata'], summary['best']
    rows = ['| Chỉ tiêu | Giá trị |', '| --- | ---: |']
    for label, value in (
        ('Số ảnh train / validation', f"{metadata['counts']['train']} / {len(summary['scores'])}"),
        ('Số epoch đã chạy', metadata['epochs_completed']),
        ('Best epoch theo validation Dice', metadata['best_epoch']),
        ('Train loss tại best epoch', f"{float(best['train_loss']):.4f}"),
        ('Validation loss tại best epoch', f"{float(best['val_loss']):.4f}"),
        ('Validation Dice', f"{summary['dice']:.4f}"),
        ('Validation IoU', f"{summary['iou']:.4f}"),
        *[(f'Validation {key.title()}', f"{summary[key]:.4f}")
          for key in ('precision', 'recall') if key in summary],
        ('Trung vị Dice', f"{summary['median']:.4f}"),
        ('Số ảnh Dice ≥ 0.9', summary['high']),
        ('Số ảnh Dice < 0.5', summary['low']),
        ('Số tham số', f"{metadata['parameters']:,}"),
        ('Thời gian lượt chạy (phút)', f"{metadata['elapsed_seconds']/60:.2f}"),
    ):
        rows.append(f'| {label} | {value} |')
    return '\n'.join(rows)


def ablation_table(a1_dir, m2_dir):
    """Paired validation report from recorded checkpoints, with control checks."""
    a1, m2 = load_run_summary(a1_dir), load_run_summary(m2_dir)
    if (a1['metadata']['model_provenance']['encoder_weights'] is not None
            or m2['metadata']['model_provenance']['encoder_weights'] != 'imagenet'):
        raise ValueError('Select A1 with random encoder and M2 with ImageNet encoder')
    if a1['scores'].keys() != m2['scores'].keys():
        raise ValueError('A1/M2 validation image IDs differ')
    rows = [('| Chỉ tiêu | A1 — encoder ngẫu nhiên | M2 — encoder ImageNet |'),
            '| --- | ---: | ---: |']
    for label, values in (
        ('Validation Dice', [f"{s['dice']:.4f}" for s in (a1, m2)]),
        ('Validation IoU', [f"{s['iou']:.4f}" for s in (a1, m2)]),
        ('Trung vị Dice', [f"{s['median']:.4f}" for s in (a1, m2)]),
        ('Số ảnh Dice ≥0.9', [str(s['high']) for s in (a1, m2)]),
        ('Số ảnh Dice <0.5', [str(s['low']) for s in (a1, m2)]),
        ('Số tham số', [f"{s['metadata']['parameters']:,}" for s in (a1, m2)]),
        ('Epoch được chọn', [str(s['metadata']['best_epoch']) for s in (a1, m2)]),
        ('Số epoch thực thi', [str(s['metadata']['epochs_completed']) for s in (a1, m2)]),
        ('Thời gian ghi nhận (phút)', [f"{s['metadata']['elapsed_seconds']/60:.2f}" for s in (a1, m2)])):
        rows.append(f'| {label} | {values[0]} | {values[1]} |')
    controls = a1['metadata']['split_sha256'] == m2['metadata']['split_sha256']
    controls &= common_run_settings(a1['config']) == common_run_settings(m2['config'])
    models = [{k: v for k, v in s['config']['model'].items() if k != 'encoder_weights'} for s in (a1, m2)]
    controls &= models[0] == models[1]
    provenance = [s['metadata']['model_provenance'] for s in (a1, m2)]
    same_head = all(provenance[0][key] == provenance[1][key]
                    for key in ('decoder_initial_sha256', 'head_initial_sha256'))
    if not controls or not same_head:
        raise ValueError('A1/M2 require matching non-encoder settings and initial decoder/head')
    rows += [f'\nĐiều kiện cấu hình và split trùng khớp: **{bool(controls)}**.',
             f'\nKhởi tạo decoder và lớp đầu ra trùng khớp: **{same_head}**.',
             f"\nChênh lệch M2 − A1: **{100*(m2['dice']-a1['dice']):.2f} điểm phần trăm Dice**, **{100*(m2['iou']-a1['iou']):.2f} điểm phần trăm IoU**."]
    improved = sum(m2['scores'][key] > a1['scores'][key] for key in a1['scores'])
    worse = sum(m2['scores'][key] < a1['scores'][key] for key in a1['scores'])
    rows += [f'\nĐối chiếu từng ảnh: M2 tốt hơn ở **{improved}** ảnh, thấp hơn ở **{worse}** ảnh.',
             '\nĐây là kết quả validation của từng checkpoint được chọn, không phải đánh giá test hoặc kiểm định ý nghĩa thống kê.']
    if not all(s['metadata']['review_status']['ready_for_final_reporting'] for s in (a1,m2)):
        rows.append('\nTrạng thái rà dữ liệu: **provisional**; cần giữ giới hạn này khi diễn giải kết quả.')
    result = '\n'.join(rows)
    (Path(a1_dir) / 'A1_M2_validation_comparison.md').write_text(result+'\n', encoding='utf-8')
    return result


def compare_saved_runs(project_root, *, split_dir='splits', run_dirs=None,
                       experiments=('M1', 'M2', 'A1')):
    """Report selected runs only when their data matches the frozen split checksums."""
    root = Path(project_root)
    selected = []
    if (not experiments or len(set(experiments)) != len(experiments)
            or set(experiments) - set(EXPERIMENTS)):
        raise ValueError('Select unique experiments')
    for experiment in experiments:
        if run_dirs is not None and run_dirs.get(experiment) is None:
            continue
        directory = find_validation_run(root, experiment, split_dir=split_dir,
                                       run_dir=run_dirs.get(experiment) if run_dirs is not None else None)
        if directory is None:
            continue
        summary = load_run_summary(directory)
        meta, config = summary['metadata'], summary['config']
        signature = {'splits': meta['split_sha256'], **common_run_settings(config)}
        selected.append((experiment, meta, signature, summary))
    lines = ['| Model | Run | Best epoch | Val Dice | Val IoU | Parameters | Seconds | Review |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for experiment, meta, _, summary in selected:
        lines.append(f"| {experiment} | {meta['run_id']} | {meta['best_epoch']} | {summary['dice']:.4f} | {summary['iou']:.4f} | {meta['parameters']} | {meta['elapsed_seconds']:.1f} | {'checked' if meta['review_status']['ready_for_final_reporting'] else 'provisional'} |")
    if not selected:
        lines.append('\nNo completed full runs found.')
    elif any(item[2] != selected[0][2] for item in selected[1:]):
        lines.append('\nWARNING: split/config/seed/device settings differ; inspect saved configs before drawing controlled-comparison conclusions.')
    paired = {name: meta.get('model_provenance') for name, meta, _, _ in selected}
    if paired.get('M2') and paired.get('A1'):
        matched = all(paired['M2'][key] == paired['A1'][key] for key in ('decoder_initial_sha256','head_initial_sha256'))
        lines.append(f'\nA1/M2 decoder and head initialization match: {matched}.')
    lines.append('\nValidation only; no test/external inference. M1/M2 differ in architecture and pretraining.')
    if split_dir is not None:
        missing = sorted(set(experiments) - {item[0] for item in selected})
        lines.append(f'\nSplit directory: `{Path(split_dir).as_posix()}`.')
        if missing:
            lines.append(f"\nChưa có lượt hoàn tất được chọn trên phiên bản này: {', '.join(missing)}.")
    result = '\n'.join(lines)
    output = root / 'results/tables' / ('_'.join(experiments) + '_validation.md')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result+'\n', encoding='utf-8')
    return result
