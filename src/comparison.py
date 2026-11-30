"""Compare completed validation runs without loading models or test data."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from .utils import load_config
from statistics import mean, median
from .models import EXPERIMENTS, experiment_id as model_experiment_id


def find_completed_run(project_root, experiment, *, split_dir='splits', run_dir=None):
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


def select_completed_runs(project_root, experiments, *, run_dirs=None, split_dir='splits'):
    """Resolve explicit selections, or the latest matching run for each model."""
    choices = run_dirs or {}
    return {name: find_completed_run(project_root, name, split_dir=split_dir, run_dir=choices.get(name))
            for name in experiments}


def load_run_summary(run_dir):
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('mode') != 'full' or metadata.get('status') != 'complete':
        raise ValueError(f'Expected a completed full run: {run_dir}')
    with (run_dir / 'best_val_metrics.csv').open(encoding='utf-8-sig') as source:
        rows = list(csv.DictReader(source))
    scores = {row['image_id']: float(row['dice']) for row in rows}
    if len(scores) != len(rows) or not rows:
        raise ValueError('Per-image metrics must be nonempty with unique image IDs')
    with (run_dir / 'history.csv').open(encoding='utf-8-sig') as source:
        history = list(csv.DictReader(source))
    best = next(row for row in history if int(row['epoch']) == metadata['best_epoch'])
    return {'metadata': metadata, 'config': load_config(run_dir / 'config.yaml'),
            'scores': scores, 'history': history, 'best': best,
            'dice': mean(scores.values()), 'iou': mean(float(row['iou']) for row in rows),
            'median': median(scores.values()), 'low': sum(v < .5 for v in scores.values()),
            'high': sum(v >= .9 for v in scores.values()),
            **{key: mean(float(row[key]) for row in rows) for key in ('precision', 'recall')
               if all(key in row for row in rows)}}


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
    controls &= all(a1['config'][key] == m2['config'][key]
                    for key in ('seed', 'data', 'loader', 'training', 'evaluation'))
    models = [{k: v for k, v in s['config']['model'].items() if k != 'encoder_weights'} for s in (a1, m2)]
    controls &= models[0] == models[1]
    provenance = [s['metadata']['model_provenance'] for s in (a1, m2)]
    same_head = all(provenance[0][key] == provenance[1][key]
                    for key in ('decoder_initial_sha256', 'head_initial_sha256'))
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
        directory = find_completed_run(root, experiment, split_dir=split_dir,
                                       run_dir=run_dirs.get(experiment) if run_dirs is not None else None)
        if directory is None:
            continue
        summary = load_run_summary(directory)
        meta, config = summary['metadata'], summary['config']
        data_signature = {**config['data'], 'split_dir': Path(split_dir or 'splits').as_posix()}
        signature = {'splits': meta['split_sha256'], 'data': data_signature, 'loader': config['loader'],
                     'seed': config['seed'], 'training': config['training'], 'evaluation': config['evaluation']}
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
