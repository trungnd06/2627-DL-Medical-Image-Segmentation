"""Validate and visualize saved paired SAM predictions without loading a model."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .datasets.common import file_sha256, save_csv
from .sam_evaluation import METRICS, STRATEGIES, evaluation_inputs, protocol, protocol_digest, read_original, summarize
from .utils import load_config


def _read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def load_sam_run(project_root, run_dir, config_path='configs/sam.yaml'):
    """Accept only complete full runs matching the current data and prompt rules."""
    root = Path(project_root).resolve()
    directory = (root / run_dir).resolve()
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete' or metadata['mode'] != 'full':
        raise ValueError('Main SAM tables require a complete full run, not diagnostic/failed output')
    config = load_config(root / config_path)
    if metadata['protocol_sha256'] != protocol_digest(config) or metadata['protocol'] != protocol(config):
        raise ValueError('SAM prompt/preprocessing/selection protocol differs from the current configuration')
    samples, inputs = evaluation_inputs(root, config, metadata['splits'], final_evaluation=True)
    if (metadata['split_sha256'] != inputs['split_sha256']
            or metadata['source_content_sha256'] != inputs['source_content_sha256']
            or metadata['split_counts'] != inputs['split_counts']):
        raise ValueError('SAM run does not match the current split or source manifest')
    expected_artifacts = {'config.json', 'prompts.csv', 'per_image_metrics.csv', 'summary.json'}
    if set(metadata['artifacts_sha256']) != expected_artifacts:
        raise ValueError('Incomplete SAM result receipt')
    for name, digest in metadata['artifacts_sha256'].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f'Saved SAM artifact changed: {name}')
    rows, prompts = _read_csv(directory / 'per_image_metrics.csv'), _read_csv(directory / 'prompts.csv')
    expected_ids = {(s['split'], s['image_id']) for s in samples}
    prompt_map = {(p['split'], p['image_id']): p for p in prompts}
    if len(prompts) != len(expected_ids) or set(prompt_map) != expected_ids:
        raise ValueError('Prompt IDs do not match the complete frozen split')
    keys = [(r['strategy'], r['split'], r['image_id']) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != {(kind, *key) for kind in STRATEGIES for key in expected_ids}:
        raise ValueError('SAM score IDs are missing, duplicated or outside the frozen split')
    for row in rows:
        prompt = prompt_map[row['split'], row['image_id']]
        if row['status'] != prompt['status'] or row['status'] not in ('evaluated', 'empty_gt_not_applicable'):
            raise ValueError('Prompt applicability and metric status differ')
        if row['status'] == 'empty_gt_not_applicable':
            if any(row[name] for name in (*METRICS, 'mask_path', 'candidate_index')):
                raise ValueError('Empty GT must be recorded as not applicable, without invented scores')
            continue
        values = [float(row[name]) for name in METRICS]
        qualities = np.asarray(json.loads(row['candidate_qualities']), dtype=float)
        selected = int(row['candidate_index'])
        if (not np.isfinite(values).all() or not all(0 <= v <= 1 for v in values)
                or qualities.shape != (3,) or not np.isfinite(qualities).all()
                or selected != int(qualities.argmax()) or float(row['predicted_quality']) != qualities[selected]):
            raise ValueError('Invalid metrics or candidate selected without maximum predicted quality')
        path = (directory / row['mask_path']).resolve()
        if directory not in path.parents or file_sha256(path) != row['mask_sha256']:
            raise ValueError('Saved SAM prediction is missing or changed')
    summary = summarize(rows, metadata['splits'])
    if json.loads((directory / 'summary.json').read_text(encoding='utf-8')) != summary:
        raise ValueError('SAM summary disagrees with per-image metrics')
    return {'directory': directory, 'metadata': metadata, 'summary': summary,
            'rows': rows, 'prompts': prompt_map, 'samples': samples}


def find_sam_run(project_root, *, run_dir=None, split='val', config_path='configs/sam.yaml'):
    root = Path(project_root).resolve()
    if run_dir is not None:
        result = load_sam_run(root, run_dir, config_path)
        if split not in result['metadata']['splits']:
            raise ValueError(f'Selected SAM run does not contain {split}')
        return result
    candidates = sorted((root / 'results/SAM').glob('*/metadata.json'), reverse=True)
    for path in candidates:
        metadata = json.loads(path.read_text(encoding='utf-8'))
        if metadata.get('status') == 'complete' and metadata.get('mode') == 'full' and split in metadata['splits']:
            # Stale runs may remain on disk, but are never silently mixed into a table.
            try:
                return load_sam_run(root, path.parent, config_path)
            except (ValueError, FileNotFoundError, KeyError):
                continue
    return None


def _paired(result, split):
    return {kind: {r['image_id']: r for r in result['rows']
                   if r['split'] == split and r['strategy'] == kind and r['status'] == 'evaluated'}
            for kind in STRATEGIES}


def report_sam(project_root, *, run_dir=None, split='val', config_path='configs/sam.yaml'):
    """Write a separate oracle-prompt table and computed, paired interpretation."""
    result = find_sam_run(project_root, run_dir=run_dir, split=split, config_path=config_path)
    if result is None:
        return None
    directory = result['directory']
    summaries = [row for row in result['summary'] if row['split'] == split]
    lines = [f'### SAM ViT-B — {split}', '', f'Run: `{directory.name}`. Trọng số đóng băng; prompt lấy từ nhãn thật.', '',
             '| Prompt | Đã đánh giá / tổng | GT rỗng, bỏ qua | Dice | IoU | Precision | Recall | Trung vị Dice |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in summaries:
        numbers = ['N/A' if row[k] is None else f'{row[k]:.4f}' for k in (*METRICS, 'median_dice')]
        label = 'S1: một điểm foreground' if row['strategy'] == 'S1' else 'S2: box sát nhãn'
        lines.append(f'| {label} | {row["evaluated"]}/{row["total"]} | {row["empty_gt_skipped"]} | ' + ' | '.join(numbers) + ' |')
    paired = _paired(result, split)
    ids = sorted(paired['S1'])
    examples = []
    if ids:
        delta = {key: float(paired['S2'][key]['dice']) - float(paired['S1'][key]['dice']) for key in ids}
        mean_dice = {key: (float(paired['S1'][key]['dice']) + float(paired['S2'][key]['dice'])) / 2 for key in ids}
        epsilon = 1e-7
        wins, losses = sum(v > epsilon for v in delta.values()), sum(v < -epsilon for v in delta.values())
        lines += ['', f'Trên cùng {len(ids)} ảnh có prompt hợp lệ, Dice trung bình của S2 − S1 = **{np.mean(list(delta.values())):+.4f}**. '
                  f'S2 cao hơn trên {wins} ảnh, thấp hơn trên {losses} ảnh và tương đương trên {len(ids) - wins - losses} ảnh (sai số 1e-7).', '',
                  'Khác biệt này phản ánh lượng thông tin của prompt trên cùng mô hình. Box cung cấp phạm vi không gian; một điểm chỉ xác định một vị trí foreground. '
                  'Không suy từ kết quả này rằng một loại prompt luôn tốt hơn trên mọi ảnh.']
        dice = {kind: np.array([float(paired[kind][key]['dice']) for key in ids]) for kind in STRATEGIES}
        high_quality_errors = {
            kind: sum(float(row['predicted_quality']) >= 0.9 and float(row['iou']) < 0.5
                      for row in paired[kind].values()) for kind in STRATEGIES}
        lines += ['', '| Phân bố trên ảnh có prompt hợp lệ | S1 | S2 |', '| --- | ---: | ---: |',
                  f'| Dice ≥ 0.9 | {(dice["S1"] >= 0.9).sum()}/{len(ids)} | {(dice["S2"] >= 0.9).sum()}/{len(ids)} |',
                  f'| Dice < 0.5 | {(dice["S1"] < 0.5).sum()}/{len(ids)} | {(dice["S2"] < 0.5).sum()}/{len(ids)} |',
                  '| Phân vị 25%–75% của Dice | '
                  + ' | '.join(f'{np.quantile(dice[kind], 0.25):.4f}–{np.quantile(dice[kind], 0.75):.4f}' for kind in STRATEGIES) + ' |',
                  f'| Điểm SAM ≥ 0.9 nhưng IoU < 0.5 | {high_quality_errors["S1"]}/{len(ids)} | {high_quality_errors["S2"]}/{len(ids)} |', '',
                  'Phân vị mô tả mức phân tán giữa các ảnh, không phải khoảng tin cậy. '
                  'Các ca có điểm SAM cao nhưng IoU thấp cho thấy điểm chọn ứng viên chưa bảo đảm chất lượng phân đoạn trên dữ liệu này; '
                  'vẫn giữ nguyên quy tắc chọn bằng điểm SAM, không thay bằng IoU thật.']
        ordered = (sorted(ids, key=lambda key: (mean_dice[key], key))[:2]
                   + sorted(ids, key=lambda key: (-mean_dice[key], key))[:2]
                   + sorted(ids, key=lambda key: (-abs(delta[key]), key))[:2])
        examples = list(dict.fromkeys(ordered))
        save_csv(directory / f'{split}_paired_differences.csv', ('image_id', 'S1_dice', 'S2_dice', 'S2_minus_S1'),
                 [{'image_id': key, 'S1_dice': paired['S1'][key]['dice'], 'S2_dice': paired['S2'][key]['dice'],
                   'S2_minus_S1': delta[key]} for key in ids])
    lines += ['', 'Điểm chất lượng dùng chọn mask là dự đoán của SAM, không phải IoU thực đo. Dice/IoU được tính sau khi chọn mask, '
              'trên ảnh gốc rồi lấy trung bình theo ảnh. Không dùng nhãn để chọn ứng viên hoặc sửa prompt theo dự đoán.', '',
              'Đây là **zero-shot với oracle prompt**, không phải phân đoạn tự động chỉ từ ảnh. '
              'Bảng này tách khỏi các mô hình học có giám sát; không diễn giải chênh lệch thành ưu thế kiến trúc vì dữ liệu tiền huấn luyện, '
              'độ phân giải và thông tin đầu vào khác nhau. Không có định danh bệnh nhân để xác minh độc lập hoặc chứng minh dữ liệu SAM chưa từng chứa ảnh liên quan.']
    if split == 'val':
        lines += ['', 'Kết quả thuộc validation. Kvasir test và CVC-ClinicDB vẫn dành cho đánh giá cuối ở bước 9; '
                  'không dùng chúng để sửa quy tắc prompt, threshold hay lựa chọn mask.']
    markdown = '\n'.join(lines) + '\n'
    (directory / f'{split}_report.md').write_text(markdown, encoding='utf-8')
    save_csv(directory / f'{split}_summary.csv', tuple(summaries[0]), summaries)
    return {**result, 'markdown': markdown, 'example_ids': examples, 'split': split}


def plot_sam_metrics(result):
    """Distributions and paired behavior, rather than inapplicable training curves."""
    import matplotlib.pyplot as plt
    paired = _paired(result, result['split'])
    ids = sorted(paired['S1'])
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    if ids:
        for axis, metric in zip(axes[0], ('dice', 'iou')):
            axis.boxplot([[float(paired[k][i][metric]) for i in ids] for k in STRATEGIES])
            axis.set_xticks([1, 2], STRATEGIES)
            axis.set(title=metric.title() + ' at original resolution', ylabel=metric.title(), ylim=(-0.03, 1.03))
        s1 = [float(paired['S1'][i]['dice']) for i in ids]
        s2 = [float(paired['S2'][i]['dice']) for i in ids]
        axes[1, 0].scatter(s1, s2, s=18, alpha=0.65)
        axes[1, 0].plot([0, 1], [0, 1], '--', color='gray')
        axes[1, 0].set(xlabel='S1 Dice', ylabel='S2 Dice', title='Same image, two prompts', xlim=(0, 1), ylim=(0, 1))
        for kind in STRATEGIES:
            axes[1, 1].scatter([float(paired[kind][i]['predicted_quality']) for i in ids],
                               [float(paired[kind][i]['iou']) for i in ids], s=14, alpha=0.6, label=kind)
        axes[1, 1].set(xlabel='SAM predicted quality (selected mask)', ylabel='Observed IoU', title='Quality score vs. measured overlap')
        axes[1, 1].legend()
    else:
        for axis in axes.flat:
            axis.text(0.5, 0.5, 'No applicable prompts', ha='center', transform=axis.transAxes)
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.suptitle(f'SAM ViT-B | {result["split"]} | oracle prompts | n={len(ids)}')
    path = result['directory'] / f'{result["split"]}_metrics.png'
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_sam_predictions(result):
    """Read saved native-size masks; no inference or checkpoint is needed."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    ids, split = result['example_ids'], result['split']
    if not ids:
        return None
    paired = _paired(result, split)
    samples = {s['image_id']: s for s in result['samples'] if s['split'] == split}
    figure, axes = plt.subplots(len(ids), 4, figsize=(14, 3.3 * len(ids)), squeeze=False, layout='constrained')
    for index, key in enumerate(ids):
        rgb, target = read_original(samples[key])
        masks = [None, target]
        for kind in STRATEGIES:
            with Image.open(result['directory'] / paired[kind][key]['mask_path']) as source:
                mask = np.array(source) > 127
            if mask.shape != target.shape:
                raise ValueError('Saved prediction no longer has the original shape')
            masks.append(mask)
        prompt = result['prompts'][split, key]
        for column, (axis, mask) in enumerate(zip(axes[index], masks)):
            shown = rgb.copy()
            if mask is not None:
                shown[mask] = (0.55 * shown[mask] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
            axis.imshow(shown)
            axis.axis('off')
            if column >= 2:
                kind = STRATEGIES[column - 2]
                score = paired[kind][key]
                axis.set_title(f'{kind} | Dice {float(score["dice"]):.3f} | IoU {float(score["iou"]):.3f}')
            else:
                axis.set_title('Original RGB' if column == 0 else 'Ground truth')
        axes[index, 0].set_title(Path(key).name, fontsize=8)
        axes[index, 2].scatter(int(prompt['point_x']), int(prompt['point_y']), c='lime', s=60, marker='*', edgecolors='black')
        x1, y1, x2, y2 = [int(prompt[k]) for k in ('box_xmin', 'box_ymin', 'box_xmax', 'box_ymax')]
        axes[index, 3].add_patch(Rectangle((x1 - 0.5, y1 - 0.5), x2 - x1 + 1, y2 - y1 + 1,
                                         fill=False, edgecolor='lime', linewidth=1.5))
    figure.suptitle('Oracle prompts | low/high mean Dice and largest S1/S2 differences')
    path = result['directory'] / f'{split}_predictions.png'
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path
