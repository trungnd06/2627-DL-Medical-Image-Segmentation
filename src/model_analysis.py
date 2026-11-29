"""Validation analysis for M1/M2/M3; no downloads, training or test inference."""

import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, quantiles

from PIL import Image

from .comparison import find_completed_run, load_run_summary
from .datasets.common import file_sha256, save_csv

MODELS = ('M1', 'M2', 'M3')


def _split_ids(root, split_dir, filename):
    entries = [line.partition('#')[0].strip() for line in
               (root / split_dir / filename).read_text(encoding='utf-8-sig').splitlines()]
    entries = list(filter(None, entries))
    if any(Path(item).name != item or '/' in item or '\\' in item or ':' in item for item in entries):
        raise ValueError('Expected plain filenames or stems in split lists')
    ids = [f'Kvasir-SEG/{Path(item).stem}.jpg' for item in entries]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Split IDs must be nonempty and unique')
    return ids


def architecture_runs(project_root, run_dirs, split_dir='splits'):
    """Require completed runs, identical validation IDs and common settings."""
    root = Path(project_root).resolve()
    if set(run_dirs) != set(MODELS) or any(value is None for value in run_dirs.values()):
        raise ValueError('Select a completed run for each of M1/M2/M3')
    directories, summaries = {}, {}
    ids = set(_split_ids(root, split_dir, 'kvasir_val.txt'))
    for name in MODELS:
        directory = find_completed_run(root, name, split_dir=split_dir, run_dir=run_dirs[name])
        summary = load_run_summary(directory)
        if set(summary['scores']) != ids:
            raise ValueError(f'{name}: per-image scores do not cover exactly the frozen validation split')
        directories[name], summaries[name] = directory, summary
    signatures = []
    for summary in summaries.values():
        config = summary['config']
        signature = {key: config[key] for key in ('seed', 'loader', 'training', 'evaluation')}
        signature['data'] = {**config['data'], 'split_dir': Path(split_dir).as_posix()}
        signatures.append(signature)
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError('M1/M2/M3 common settings differ; inspect configs before a controlled comparison')
    return directories, summaries


def analyze_architecture_runs(project_root, run_dirs, *, split_dir='splits'):
    """Paired Dice/IoU, train-defined area groups and reproducible example IDs.

    Reads original train/val masks with manifest verification. Group thresholds
    use nonempty TRAIN masks only, matching step 2. No test/external masks read.
    """
    root = Path(project_root).resolve()
    directories, summaries = architecture_runs(root, run_dirs, split_dir)
    config = summaries['M3']['config']
    manifest = json.loads((root / 'data/dataset_manifest.json').read_text(encoding='utf-8'))
    checksums = manifest['datasets']['Kvasir-SEG']['files_sha256']
    threshold = config['data']['mask_threshold']

    def area_ratio(image_id):
        filename = image_id.split('/', 1)[1]
        relative = f'masks/{filename}'
        path = root / 'data/Kvasir-SEG' / relative
        if file_sha256(path) != checksums[relative]:
            raise ValueError(f'Mask checksum changed: {image_id}')
        with Image.open(path) as image:
            gray = image.convert('L')
            return sum(gray.histogram()[threshold + 1:]) / (gray.width * gray.height)

    train_ratios = [area_ratio(key) for key in _split_ids(root, split_dir, 'kvasir_train.txt')]
    nonempty = [value for value in train_ratios if value > 0]
    if len(nonempty) < 3:
        raise ValueError('Need at least three nonempty training masks for size tertiles')
    q1, q2 = quantiles(nonempty, n=3, method='inclusive')
    score_rows = {}
    for name, directory in directories.items():
        with (directory / 'best_val_metrics.csv').open(encoding='utf-8-sig') as source:
            score_rows[name] = {row['image_id']: row for row in csv.DictReader(source)}
    per_image = []
    for image_id in sorted(summaries['M3']['scores']):
        ratio = area_ratio(image_id)
        group = 'empty' if ratio == 0 else 'small' if ratio <= q1 else 'medium' if ratio <= q2 else 'large'
        row = {'image_id': image_id, 'area_ratio': ratio, 'size_group': group}
        for name in MODELS:
            for metric in ('dice', 'iou'):
                row[f'{name}_{metric}'] = float(score_rows[name][image_id][metric])
        row['M3_minus_M2_dice'] = row['M3_dice'] - row['M2_dice']
        per_image.append(row)

    grouped = []
    for group in ('small', 'medium', 'large', 'empty'):
        samples = [row for row in per_image if row['size_group'] == group]
        for name in MODELS:
            grouped.append({'size_group': group, 'samples': len(samples), 'model': name,
                            **{metric: mean(row[f'{name}_{metric}'] for row in samples) if samples else ''
                               for metric in ('dice', 'iou')}})
    lines = ['| Nhóm polyp | Số ảnh | M1 Dice / IoU | M2 Dice / IoU | M3 Dice / IoU |',
             '| --- | ---: | ---: | ---: | ---: |']
    for offset, label in enumerate(('Nhỏ', 'Vừa', 'Lớn', 'Rỗng')):
        entries = grouped[offset * 3:offset * 3 + 3]
        values = [f"{row['dice']:.4f} / {row['iou']:.4f}" if row['samples'] else '—' for row in entries]
        lines.append(f"| {label} | {entries[0]['samples']} | " + ' | '.join(values) + ' |')
    lines += [f'\nNgưỡng diện tích lấy từ {len(nonempty)} mask train không rỗng: **{q1:.2%}** và **{q2:.2%}**.',
              '\nNhóm ít ảnh chỉ cung cấp mô tả, chưa đủ để kết luận ổn định theo kích thước.',
              '\n| Cặp đối chiếu | Δ Dice (điểm %) | Δ IoU (điểm %) | Dice tăng / giảm / bằng |',
              '| --- | ---: | ---: | ---: |']
    for first, second in combinations(MODELS, 2):
        differences = [row[f'{second}_dice'] - row[f'{first}_dice'] for row in per_image]
        improved = sum(value > 0 for value in differences)
        worse = sum(value < 0 for value in differences)
        delta_iou = mean(row[f'{second}_iou'] - row[f'{first}_iou'] for row in per_image)
        lines.append(f'| {second} − {first} | {100*mean(differences):+.2f} | {100*delta_iou:+.2f} | '
                     f'{improved} / {worse} / {len(differences)-improved-worse} |')
    m3, m2 = summaries['M3'], summaries['M2']
    lines += [f"\nM3 có **{m3['low']}/{len(per_image)}** ảnh Dice < 0.5 và **{m3['high']}/{len(per_image)}** ảnh Dice ≥ 0.9; "
              f"M2 tương ứng là **{m2['low']}** và **{m2['high']}** ảnh.",
              '\nĐối chiếu tại checkpoint tốt nhất của từng run theo validation Dice. '
              'Các kiến trúc và cách khởi tạo khác nhau; bảng này chưa tách riêng tác động của attention. '
              f"Kết quả thuộc validation, seed **{config['seed']}**; chưa có đánh giá test/external hoặc độ lệch chuẩn qua nhiều seed."]
    if not all(s['metadata']['review_status']['ready_for_final_reporting'] for s in summaries.values()):
        lines.append('\nTrạng thái rà ảnh còn provisional; giữ giới hạn này khi báo cáo.')
    # Fixed rule: two M3 failures, two largest M3 gains and two largest M3 losses.
    candidates = (sorted(per_image, key=lambda r: (r['M3_dice'], r['image_id']))[:2]
                  + sorted(per_image, key=lambda r: (-r['M3_minus_M2_dice'], r['image_id']))[:2]
                  + sorted(per_image, key=lambda r: (r['M3_minus_M2_dice'], r['image_id']))[:2])
    selected_ids = list(dict.fromkeys(row['image_id'] for row in candidates))
    output = root / 'results/tables'
    save_csv(output / 'M1_M2_M3_validation_per_image.csv', list(per_image[0]), per_image)
    save_csv(output / 'M1_M2_M3_validation_by_size.csv', list(grouped[0]), grouped)
    report = '\n'.join(lines)
    (output / 'M1_M2_M3_validation_analysis.md').write_text(report + '\n', encoding='utf-8')
    return {'markdown': report, 'example_ids': selected_ids, 'size_thresholds': (q1, q2),
            'per_image': per_image, 'run_dirs': directories}


def load_checkpoint_model(run_dir, device='cpu'):
    """Restore the trained state without requesting initialization weights."""
    import torch
    from .models.unet import UNet
    from .models.pretrained_unet import PretrainedUNet
    from .models.segformer import SegFormer

    checkpoint = torch.load(Path(run_dir) / 'best.pt', map_location='cpu', weights_only=True)
    config = checkpoint['config']
    options = config['model']
    if options['name'] == 'unet':
        model = UNet(channels=options['channels'], output_channels=1)
    elif options['name'] == 'pretrained_unet':
        model = PretrainedUNet(None, decoder_channels=options['decoder_channels'], init_seed=config['seed'])
    elif options['name'] == 'segformer':
        kwargs = {key: value for key, value in options.items() if key not in ('name', 'output_channels', 'encoder_weights')}
        model = SegFormer(encoder_weights=None, **kwargs, init_seed=config['seed'])
    else:
        raise ValueError('Unsupported checkpoint model')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.to(device).eval()
