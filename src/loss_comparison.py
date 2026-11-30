"""Controlled M2/L1/L2/L3 validation comparison, independent of training kernels."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

from .comparison import load_run_summary, select_completed_runs
from .datasets.common import save_csv
from .losses import loss_definition, LOSS_LABELS
from .model_analysis import split_image_ids
from .utils import load_config

LOSS_MODELS = ('M2', 'L1', 'L2', 'L3')
METRICS = ('dice', 'iou', 'precision', 'recall')
LOSS_FIELDS = {'loss', 'loss_params', 'bce_weight', 'dice_weight'}


def _common_config(config, split_dir):
    return {'seed': config['seed'], 'model': config['model'],
            'data': {**config['data'], 'split_dir': Path(split_dir).as_posix()},
            'loader': config['loader'], 'evaluation': config['evaluation'],
            'training': {key: value for key, value in config['training'].items() if key not in LOSS_FIELDS}}


def validate_loss_configs(project_root):
    """Check the planned ablation before spending time on full training."""
    root = Path(project_root)
    paths = {'M2': 'pretrained_unet.yaml', 'L1': 'loss_dice.yaml',
             'L2': 'loss_focal.yaml', 'L3': 'loss_tversky.yaml'}
    configs = {name: load_config(root / 'configs' / path) for name, path in paths.items()}
    expected = dict(zip(LOSS_MODELS, ('bce_dice', 'dice', 'focal', 'tversky')))
    reference = _common_config(configs['M2'], configs['M2']['data']['split_dir'])
    if reference['model']['name'] != 'pretrained_unet' or reference['model']['encoder_weights'] != 'imagenet':
        raise ValueError('Loss ablation requires ImageNet U-Net–ResNet34')
    for name, config in configs.items():
        loss_definition(config['training'])
        if config['training']['loss'] != expected[name] or _common_config(config, config['data']['split_dir']) != reference:
            raise ValueError(f'{name}: planned settings differ outside the loss')
    return configs


def _controls(summary, split_dir):
    config, metadata = summary['config'], summary['metadata']
    provenance = metadata.get('model_provenance') or {}
    required = ('encoder_initial_sha256', 'decoder_initial_sha256', 'head_initial_sha256')
    if not all(provenance.get(key) for key in required):
        raise ValueError('Run is missing encoder/decoder/head initialization checksums')
    return {**_common_config(config, split_dir),
            'split_sha256': metadata['split_sha256'],
            'source_manifest_sha256': metadata['source_manifest_sha256'],
            'initialization': {key: provenance[key] for key in required}}


def loss_runs(project_root, *, run_dirs=None, split_dir='splits', require_all=True):
    """Allow only identical non-loss settings and identical initial weights."""
    root = Path(project_root).resolve()
    choices = select_completed_runs(root, LOSS_MODELS, run_dirs=run_dirs, split_dir=split_dir)
    missing = [name for name, path in choices.items() if path is None]
    if require_all and missing:
        raise ValueError(f"Missing completed full runs: {', '.join(missing)}")
    directories = {name: path for name, path in choices.items() if path is not None}
    summaries = {}
    ids = set(split_image_ids(root, split_dir, 'kvasir_val.txt'))
    train_count = len(split_image_ids(root, split_dir, 'kvasir_train.txt'))
    for name, directory in directories.items():
        summary = load_run_summary(directory)
        if set(summary['scores']) != ids or summary['metadata']['counts'] != {'train': train_count, 'val': len(ids)}:
            raise ValueError(f'{name}: counts or validation IDs differ from frozen splits')
        with (directory / 'best_val_metrics.csv').open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        per_image = {row['image_id']: {key: float(row[key]) for key in METRICS} for row in rows}
        if any(not math.isfinite(v) or not 0 <= v <= 1 for scores in per_image.values() for v in scores.values()):
            raise ValueError(f'{name}: nonfinite or invalid per-image metric')
        averages = {key: mean(row[key] for row in per_image.values()) for key in METRICS}
        if (any(abs(averages[key] - float(summary['best'][f'val_{key}'])) > 1e-6 for key in METRICS)
                or abs(averages['dice'] - summary['metadata']['best_dice']) > 1e-6):
            raise ValueError(f'{name}: history/metadata and best per-image metrics disagree')
        summary.update(per_image=per_image, averages=averages)
        summaries[name] = summary
    signatures = [_controls(summary, split_dir) for summary in summaries.values()]
    if signatures and any(value != signatures[0] for value in signatures[1:]):
        raise ValueError('Loss comparison requires matching non-loss settings, split/source checksums and initial encoder/decoder/head')
    return directories, summaries


def compare_loss_runs(project_root, *, run_dirs=None, split_dir='splits'):
    """Write actual metrics only; missing runs remain missing, with no inference."""
    root = Path(project_root).resolve()
    directories, summaries = loss_runs(root, run_dirs=run_dirs, split_dir=split_dir, require_all=False)
    lines = ['| Run | Loss và tham số | Dice | IoU | Precision | Recall | Best / cuối | Phút |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    definitions = {}
    for name, summary in summaries.items():
        definition = loss_definition(summary['config']['training'])
        definitions[name] = definition
        parameters = ', '.join(f'{key}={value:g}' for key, value in definition['parameters'].items())
        values = ' | '.join(f"{summary['averages'][key]:.4f}" for key in METRICS)
        metadata = summary['metadata']
        lines.append(f"| {name} | {LOSS_LABELS[definition['name']]} ({parameters}) | {values} | "
                     f"{metadata['best_epoch']} / {metadata['epochs_completed']} | {metadata['elapsed_seconds']/60:.2f} |")
    missing = [name for name in LOSS_MODELS if name not in summaries]
    if missing:
        lines.append(f"\nChưa có lượt full tương thích: **{', '.join(missing)}**. Bảng chưa đủ để kết luận về ba loss.")
    lines += ['\nMỗi checkpoint được chọn bằng validation Dice; các metric lấy tại cùng checkpoint và ở độ phân giải gốc.',
              '\nKhông so độ lớn loss giữa các hàm. Precision thấp cho thấy tỷ lệ dự đoán foreground sai cao hơn; '
              'Recall thấp cho thấy bỏ sót foreground nhiều hơn. Cần đọc cùng Dice/IoU và overlay.']
    if not missing:
        base = summaries['M2']
        lines += ['\n| Đối chiếu với M2 | Δ Dice (điểm %) | Δ IoU (điểm %) | Δ Precision (điểm %) | Δ Recall (điểm %) | Dice tăng / giảm / bằng |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        for name in LOSS_MODELS[1:]:
            summary = summaries[name]
            delta = ' | '.join(f"{100*(summary['averages'][key]-base['averages'][key]):+.2f}" for key in METRICS)
            differences = [summary['scores'][key] - base['scores'][key] for key in base['scores']]
            better, worse = sum(v > 0 for v in differences), sum(v < 0 for v in differences)
            lines.append(f'| {name} − M2 | {delta} | {better} / {worse} / {len(differences)-better-worse} |')
        tradeoffs = {
            (True, True): 'Precision và Recall đều không thấp hơn M2 trong lượt này',
            (False, False): 'Precision và Recall đều thấp hơn M2 trong lượt này',
            (False, True): 'Recall cao hơn hoặc bằng nhưng Precision thấp hơn: cần xem đánh đổi bỏ sót/dự đoán thừa',
            (True, False): 'Precision cao hơn hoặc bằng nhưng Recall thấp hơn: cần xem các vùng foreground bị bỏ sót',
        }
        for name in LOSS_MODELS[1:]:
            scores = summaries[name]['averages']
            statement = tradeoffs[(scores['precision'] >= base['averages']['precision'],
                                  scores['recall'] >= base['averages']['recall'])]
            lines.append(f"\n**{name}:** {statement}. Có **{summaries[name]['low']}** ảnh Dice <0.5 và "
                         f"**{summaries[name]['high']}** ảnh Dice ≥0.9; M2 tương ứng **{base['low']}** và **{base['high']}** ảnh.")
        lines.append('\nĐã đối chiếu cùng cấu hình ngoài loss, source/split checksum và hash khởi tạo encoder/decoder/head.')
    if summaries:
        sample = next(iter(summaries.values()))
        metadata = sample['metadata']
        lines.append(f"\nValidation seed **{sample['config']['seed']}**, **{metadata['counts']['val']}** ảnh, "
                     f"**{metadata['parameters']:,}** tham số. Một seed chưa cho độ ổn định hoặc ý nghĩa thống kê; chưa đánh giá test/ClinicDB.")
        if not all(s['metadata']['review_status']['ready_for_final_reporting'] for s in summaries.values()):
            lines.append('\nTrạng thái rà dữ liệu còn provisional; chưa dùng làm kết quả cuối.')
    output = root / 'results/tables'
    output.mkdir(parents=True, exist_ok=True)
    markdown = '\n'.join(lines)
    (output / 'M2_L1_L2_L3_validation.md').write_text(markdown + '\n', encoding='utf-8')
    (output / 'M2_L1_L2_L3_selection.json').write_text(json.dumps({
        'runs': {name: directory.relative_to(root).as_posix() for name, directory in directories.items()},
        'loss_definitions': definitions, 'missing': missing}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    examples = []
    if not missing:
        per_image = []
        for image_id in sorted(summaries['M2']['scores']):
            row = {'image_id': image_id}
            for name in LOSS_MODELS:
                row.update({f'{name}_{key}': summaries[name]['per_image'][image_id][key] for key in METRICS})
            per_image.append(row)
        save_csv(output / 'M2_L1_L2_L3_validation_per_image.csv', list(per_image[0]), per_image)
        candidates = (sorted(per_image, key=lambda r: (r['M2_recall'], r['image_id']))[:2]
                      + sorted(per_image, key=lambda r: (r['L3_precision'], r['image_id']))[:2]
                      + sorted(per_image, key=lambda r: (
                          -(max(r[f'{name}_dice'] for name in LOSS_MODELS) - min(r[f'{name}_dice'] for name in LOSS_MODELS)),
                          r['image_id']))[:2])
        examples = list(dict.fromkeys(row['image_id'] for row in candidates))
    return {'markdown': markdown, 'run_dirs': directories, 'example_ids': examples, 'missing': missing}


def plot_loss_comparison(project_root, *, run_dirs=None, split_dir='splits'):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    _, summaries = loss_runs(project_root, run_dirs=run_dirs, split_dir=split_dir)
    figure = Figure(figsize=(12, 8), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    for (name, summary), color in zip(summaries.items(), ('#1768ac', '#e67700', '#397d43', '#9c38a6')):
        epochs = [int(row['epoch']) for row in summary['history']]
        for axis, metric in zip(axes.flat, METRICS):
            axis.plot(epochs, [float(row[f'val_{metric}']) for row in summary['history']], color=color, label=name)
            axis.scatter([summary['metadata']['best_epoch']], [float(summary['best'][f'val_{metric}'])],
                         color=color, marker='*', s=80, zorder=4)
            axis.set(title=f'Validation {metric.title()}', xlabel='Epoch', ylim=(0, 1.02))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=.25)
    for axis in axes.flat:
        axis.legend()
    figure.suptitle('M2 / L1 / L2 / L3 — common validation metrics')
    figure.supxlabel('Stars: best validation Dice checkpoint. Loss magnitudes are not compared.', fontsize=9)
    path = Path(project_root) / 'results/figures/M2_L1_L2_L3_validation_curves.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    return path


def save_loss_predictions(project_root, *, run_dirs=None, split_dir='splits', device='cpu'):
    from .visualization import _save_comparison_predictions

    report = compare_loss_runs(project_root, run_dirs=run_dirs, split_dir=split_dir)
    directories, summaries = loss_runs(project_root, run_dirs=run_dirs, split_dir=split_dir)
    path = Path(project_root) / 'results/figures/M2_L1_L2_L3_validation_examples.png'
    return _save_comparison_predictions(project_root, directories, summaries, report['example_ids'], path,
                                        split_dir=split_dir, device=device)
