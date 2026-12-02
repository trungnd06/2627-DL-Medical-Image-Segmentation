"""Reproduce final tables/figures from stored native-resolution predictions."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image

from .comparison import ablation_table
from .datasets.common import save_csv
from .evaluation_protocol import load_protocol, planned_pairs, select_run, write_json, size_group
from .final_evaluation import METRICS, final_directory, load_final_result
from .loss_comparison import loss_runs
from .sam_reporting import report_sam

GROUPS = {'architecture': ('M1', 'M2', 'M3'), 'pretraining': ('A1', 'M2'), 'loss': ('M2', 'L1', 'L2', 'L3')}
GROUP_LABELS = {'architecture': 'So sánh kiến trúc', 'pretraining': 'Ảnh hưởng của pretraining', 'loss': 'So sánh hàm loss'}


def _aggregate(rows, keys):
    """First average images within a run, then seeds; sample std needs >=2 seeds."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for key, values in groups.items():
        result.append({**dict(zip(keys, key)), 'seed_count': len(values),
            'seeds': ','.join(str(v['seed']) for v in values), 'images_per_seed': values[0]['samples'],
            **{f'{k}_mean': mean(v[k] for v in values) for k in METRICS},
            **{f'{k}_std': stdev(v[k] for v in values) if len(values) > 1 else None for k in METRICS}})
    return result


def _table(rows):
    lines = ['| Mô hình | Tập | Seed | Số ảnh/seed | Dice | IoU | Precision | Recall |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        metrics = [f'{row[k+"_mean"]:.4f}' + (f' ± {row[k+"_std"]:.4f}' if row[k+'_std'] is not None else ' (1 seed)')
                   for k in METRICS]
        lines.append(f'| {row["model"]} | {row["split"]} | {row["seeds"]} | {row["images_per_seed"]} | ' + ' | '.join(metrics) + ' |')
    return '\n'.join(lines)


def collect_final(root, lock):
    results, missing = {}, []
    for name, seed in planned_pairs(lock):
        directory = final_directory(root, lock) / name / f'seed{seed}'
        if not (directory / 'metadata.json').exists():
            missing.append(f'{name}/{seed}')
            continue
        metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('status') != 'complete':
            missing.append(f'{name}/{seed} ({metadata.get("status")})')
            continue
        results[name, seed] = load_final_result(root, lock, name, seed)
    return results, missing


def result_tables(results, splits):
    """Derive all trained-model tables from validated per-image results."""
    per_run, by_size, resources = [], [], []
    for (name, seed), result in results.items():
        metadata = result['metadata']
        resources.append({'model': name, 'seed': seed, 'run_dir': metadata['run_dir'],
            **{k: metadata[k] for k in ('checkpoint_sha256', 'selected_epoch', 'parameters', 'training_seconds',
                'training_hardware', 'hardware', 'precision', 'elapsed_seconds', 'peak_cuda_memory_mb')}})
        for split in splits:
            rows = [r for r in result['rows'] if r['split'] == split]
            per_run.append({'model': name, 'seed': seed, 'split': split, 'samples': len(rows),
                **{k: mean(float(r[k]) for r in rows) for k in METRICS},
                'dice_below_05': sum(float(r['dice']) < .5 for r in rows),
                'target_empty': sum(int(r['target_empty']) for r in rows),
                'prediction_empty': sum(int(r['prediction_empty']) for r in rows)})
            for group in ('small', 'medium', 'large', 'empty'):
                selected = [r for r in rows if r['size_group'] == group]
                if selected:
                    by_size.append({'model': name, 'seed': seed, 'split': split, 'size_group': group,
                        'samples': len(selected), **{k: mean(float(r[k]) for r in selected) for k in METRICS}})
    aggregate = _aggregate(per_run, ('model', 'split'))
    size_aggregate = _aggregate(by_size, ('model', 'split', 'size_group'))
    tables = {'per_run': per_run, 'all_available': aggregate, 'by_size_per_run': by_size,
              'by_size': size_aggregate, 'resources': resources}
    score_index = {(r['model'], r['seed'], r['split']): r for r in per_run}
    for title, models in GROUPS.items():
        seeds = sorted(set.intersection(*[{s for (m, s) in results if m == name} for name in models]))
        tables[title] = _aggregate([score_index[name, seed, split] for name in models for seed in seeds
                                   for split in splits], ('model', 'split'))
    return tables


def load_report_tables(project_root, lock, *, results=None, names=None):
    """Reject stale/edited summary CSVs before exporting report or README figures."""
    root = Path(project_root).resolve()
    if results is None:
        results, missing = collect_final(root, lock)
        if missing:
            raise ValueError(f'Incomplete final results: {missing}')
    if set(results) != set(planned_pairs(lock)):
        raise ValueError('Publication assets require all planned model/seed results')
    derived = result_tables(results, lock['plan']['splits'])
    selected = names if names is not None else ('architecture', 'pretraining', 'loss', 'by_size', 'resources')
    directory = root / 'results/tables' / f'final_{lock["lock_id"][:12]}'
    for name in selected:
        path = directory / f'{name}.csv'
        with path.open(encoding='utf-8-sig', newline='') as source:
            recorded = list(csv.DictReader(source))
        expected = derived[name]
        matches = len(recorded) == len(expected)
        for actual, row in zip(recorded, expected):
            matches &= actual.keys() == row.keys()
            for key, value in row.items():
                if isinstance(value, float):
                    try:
                        matches &= math.isclose(float(actual.get(key, '')), value, rel_tol=1e-12, abs_tol=1e-12)
                    except (TypeError, ValueError):
                        matches = False
                else:
                    matches &= actual.get(key) == ('' if value is None else str(value))
        if not matches:
            raise ValueError(f'Summary CSV disagrees with validated predictions: {path}. '
                             'Regenerate with python -m scripts.evaluate report.')
    return {name: derived[name] for name in selected}


def final_report(project_root, config_path='configs/final_evaluation.yaml'):
    root = Path(project_root).resolve()
    lock = load_protocol(root, config_path)
    results, missing = collect_final(root, lock)
    output = root / 'results/tables' / f'final_{lock["lock_id"][:12]}'
    output.mkdir(parents=True, exist_ok=True)
    tables = result_tables(results, lock['plan']['splits'])
    per_run, aggregate, size_aggregate, resources = (tables[name] for name in
        ('per_run', 'all_available', 'by_size', 'resources'))
    score_index = {(r['model'], r['seed'], r['split']): r for r in per_run}
    for name in ('per_run', 'all_available', 'by_size_per_run', 'by_size', 'resources'):
        rows = tables[name]
        if rows:
            save_csv(output / f'{name}.csv', tuple(rows[0]), rows)
    lines = ['# Đánh giá cuối', '', f'Protocol: `{lock["lock_id"]}`.', '',
        'Checkpoint chọn bằng validation Dice; test/ClinicDB không tham gia chọn epoch, loss, threshold hoặc seed. '
        'Metric tính từng ảnh ở kích thước gốc rồi lấy trung bình. Mean ± std là trung bình và độ lệch chuẩn mẫu giữa các seed; '
        'một seed không có ước lượng std. Không coi độ phân tán giữa ảnh là độ ổn định giữa các lượt train.', '',
        '## Tiến độ', '', f'Đã có {len(results)}/{len(planned_pairs(lock))} lượt đánh giá mô hình train.', '',
        ('Còn thiếu: ' + ', '.join(missing)) if missing else 'Đủ các lượt mô hình train theo kế hoạch đã khóa.']
    for title, models in GROUPS.items():
        # A controlled table must use exactly the same available seeds for every model.
        seeds = sorted(set.intersection(*[{s for (m, s) in results if m == name} for name in models]))
        lines += ['', f'## {GROUP_LABELS[title]}', '']
        if not seeds:
            lines.append('Chưa đủ kết quả trên seed chung cho bảng đối chứng này.')
            continue
        for seed in seeds:
            if title == 'pretraining':
                dirs = {m: root / results[m, seed]['metadata']['run_dir'] for m in models}
                ablation_table(dirs['A1'], dirs['M2'])
            if title == 'loss':
                loss_runs(root, run_dirs={m: root / results[m, seed]['metadata']['run_dir'] for m in models})
        rows = tables[title]
        save_csv(output / f'{title}.csv', tuple(rows[0]), rows)
        table = _table(rows)
        (output / f'{title}.md').write_text(table + '\n', encoding='utf-8')
        lines += [table, '', f'Seed chung của bảng: {seeds}. '
                  'A1 và L1/L2/L3 chỉ dùng seed 42 theo kế hoạch; không coi đây là các lượt còn thiếu.']
        if title == 'loss':
            for split in lock['plan']['splits']:
                entries = [r for r in rows if r['split'] == split]
                best_precision = max(entries, key=lambda r: r['precision_mean'])
                best_recall = max(entries, key=lambda r: r['recall_mean'])
                lines.append(f'\n{split}: Precision cao nhất trong các cấu hình loss là {best_precision["model"]} '
                    f'({best_precision["precision_mean"]:.4f}); Recall cao nhất là {best_recall["model"]} '
                    f'({best_recall["recall_mean"]:.4f}). Đọc cùng Dice/IoU để xem đánh đổi dự đoán thừa và bỏ sót, '
                    'không so giá trị tuyệt đối của các hàm loss khác loại.')
        base = 'A1' if title == 'pretraining' else 'M2'
        differences = []
        for split in lock['plan']['splits']:
            for name in models:
                if name == base:
                    continue
                deltas = [{k: score_index[name, s, split][k] - score_index[base, s, split][k]
                           for k in METRICS} for s in seeds]
                differences.append({'comparison': f'{name}-{base}', 'split': split, 'seeds': ','.join(map(str, seeds)),
                    **{f'{k}_delta_mean': mean(d[k] for d in deltas) for k in METRICS}})
        lines += ['', '| Đối chiếu | Tập | Δ Dice (điểm %) | Δ IoU (điểm %) |', '| --- | --- | ---: | ---: |']
        for row in differences:
            lines.append(f'| {row["comparison"]} | {row["split"]} | '
                         f'{100*row["dice_delta_mean"]:+.2f} | {100*row["iou_delta_mean"]:+.2f} |')
        save_csv(output / f'{title}_paired_deltas.csv', tuple(differences[0]), differences)
    if aggregate:
        lines += ['', '## Toàn bộ kết quả hiện có', '', _table(aggregate), '',
            'Bảng này công bố số seed từng cấu hình. Dùng các bảng đối chứng ở trên khi số seed giữa các mô hình khác nhau.']
        lines += ['', '| Mô hình | Seed | Tập | Số ảnh Dice < 0.5 | GT rỗng | Dự đoán rỗng |',
                  '| --- | ---: | --- | ---: | ---: | ---: |']
        for row in per_run:
            lines.append(f'| {row["model"]} | {row["seed"]} | {row["split"]} | '
                f'{row["dice_below_05"]}/{row["samples"]} | {row["target_empty"]} | {row["prediction_empty"]} |')
        lines += ['', '## Chuyển nguồn dữ liệu', '', '| Mô hình | Δ Dice ClinicDB − test | Δ IoU ClinicDB − test |', '| --- | ---: | ---: |']
        for name in lock['configs']:
            pair = {r['split']: r for r in aggregate if r['model'] == name}
            if len(pair) == 2:
                lines.append(f'| {name} | {pair["external"]["dice_mean"]-pair["test"]["dice_mean"]:+.4f} | '
                             f'{pair["external"]["iou_mean"]-pair["test"]["iou_mean"]:+.4f} |')
        lines += ['', 'Hai nguồn có ảnh và phân bố khác nhau; chênh lệch chỉ mô tả khả năng chuyển nguồn trên các tập này, '
                  'không chứng minh quan hệ nhân quả hoặc độc lập theo bệnh nhân.']
    if size_aggregate:
        lines += ['', '## Kích thước polyp', '',
            f'Ngưỡng tỷ lệ diện tích lấy từ train: **{lock["size_thresholds"][0]:.2%}**, **{lock["size_thresholds"][1]:.2%}**. '
            'Không tính lại ngưỡng từ test/ClinicDB. Nhóm rỗng được ghi riêng; số ảnh và metric đầy đủ nằm trong `by_size.csv`.', '',
            '| Mô hình | Tập | Nhóm | Ảnh/seed | Seed | Dice | IoU |', '| --- | --- | --- | ---: | ---: | ---: | ---: |']
        for row in size_aggregate:
            lines.append(f'| {row["model"]} | {row["split"]} | {row["size_group"]} | {row["images_per_seed"]} | '
                         f'{row["seed_count"]} | {row["dice_mean"]:.4f} | {row["iou_mean"]:.4f} |')
    selection = final_directory(root, lock) / 'sam_selection.json'
    sam_complete = selection.exists()
    sam_summary = []
    if sam_complete:
        sam = json.loads(selection.read_text(encoding='utf-8'))
        if sam['lock_id'] != lock['lock_id']:
            raise ValueError('SAM receipt belongs to another protocol')
        lines += ['', '## SAM với oracle prompt', '']
        for split in lock['plan']['splits']:
            report = report_sam(root, run_dir=sam['run_dir'], split=split)
            sam_summary.extend(r for r in report['summary'] if r['split'] == split)
            lines.append(report['markdown'])
            sam_sizes = {}
            for sample in report['samples']:
                if sample['split'] != split:
                    continue
                with Image.open(sample['masks']) as source:
                    ratio = float((np.array(source.convert('L')) > 127).mean())
                sam_sizes[sample['image_id']] = size_group(ratio, lock['size_thresholds'])
            grouped = []
            for kind in ('S1', 'S2'):
                for group in ('small', 'medium', 'large', 'empty'):
                    selected = [r for r in report['rows'] if r['split'] == split and r['strategy'] == kind
                                and sam_sizes[r['image_id']] == group]
                    applicable = [r for r in selected if r['status'] == 'evaluated']
                    grouped.append({'prompt': kind, 'split': split, 'size_group': group,
                        'total': len(selected), 'evaluated': len(applicable),
                        **{k: mean(float(r[k]) for r in applicable) if applicable else None for k in METRICS}})
            save_csv(output / f'sam_{split}_by_size.csv', tuple(grouped[0]), grouped)
    else:
        lines += ['', 'SAM test/external chưa có kết quả; không dùng số validation thay thế.']
    lines += ['', '## Giới hạn và phân tích lỗi', '',
        'Các ca Dice thấp và bất đồng được chọn theo quy tắc cố định sau đánh giá để phân tích, không dùng để chỉnh lại mô hình. '
        'Xem overlay trước khi gán nguyên nhân như biên mờ, phản sáng, nếp gấp hoặc polyp nhỏ. '
        'Tệp rà lỗi giữ nhãn nguyên nhân để người đọc bổ sung, không tự suy đoán từ metric.', '',
        'Không có thông tin bệnh nhân/chuỗi nội soi đầy đủ; còn giới hạn rà gần trùng trong ClinicDB. '
        'Chưa xác minh được độc lập với dữ liệu tiền huấn luyện của SAM. '
        'Nếu thay đổi cấu hình sau khi xem test, phải công bố và xem đó là thí nghiệm mới.']
    markdown = '\n'.join(lines) + '\n'
    (output / 'report.md').write_text(markdown, encoding='utf-8')
    write_json(output / 'coverage.json', {'lock_id': lock['lock_id'], 'missing': missing,
        'sam_complete': sam_complete, 'complete': not missing and sam_complete})
    figures = root / 'results/figures' / output.name
    figures.mkdir(parents=True, exist_ok=True)
    return {'lock': lock, 'results': results, 'aggregate': aggregate, 'per_run': per_run,
            'by_size': size_aggregate, 'resources': resources, 'sam_summary': sam_summary, 'figures': figures,
            'directory': output, 'markdown': markdown, 'missing': missing, 'sam_complete': sam_complete}


def final_findings(report):
    """Interpret recorded results; compare architecture seeds separately from ablations."""
    scores = {(r['model'], r['split']): r for r in report['aggregate']}
    per_run = {(r['model'], r['seed'], r['split']): r for r in report['per_run']}
    required = {(name, split) for name in ('M1', 'M2', 'M3') for split in ('test', 'external')}
    if not required <= scores.keys():
        return 'Chưa đủ ba kiến trúc trên cả hai tập để tổng hợp nhận xét.'
    rows = []
    for split, label in (('test', 'Kvasir test'), ('external', 'ClinicDB')):
        m3, m2 = scores['M3', split], scores['M2', split]
        same_seeds = m3['seeds'] == m2['seeds']
        if same_seeds:
            rows.append((f'Kiến trúc — {label}',
                f'M3 đạt Dice **{m3["dice_mean"]:.4f}**, IoU **{m3["iou_mean"]:.4f}**; '
                f'chênh lệch so với M2 **{100*(m3["dice_mean"]-m2["dice_mean"]):+.2f} điểm % Dice** '
                f'và **{100*(m3["iou_mean"]-m2["iou_mean"]):+.2f} điểm % IoU** trên seed {m3["seeds"]}. '
                'Đây là so sánh các cấu hình đã thử, chưa tách riêng tác động của attention.'))
    m2, m3 = scores['M2', 'external'], scores['M3', 'external']
    if m2['dice_std'] is not None and m3['dice_std'] is not None and m2['seeds'] == m3['seeds']:
        rows.append(('Biến động giữa seed',
            f'ClinicDB: M2 có std Dice **{m2["dice_std"]:.4f}**, M3 **{m3["dice_std"]:.4f}**. '
            f'M2 trải từ **{min(r["dice"] for r in report["per_run"] if r["model"]=="M2" and r["split"]=="external"):.4f}** '
            f'đến **{max(r["dice"] for r in report["per_run"] if r["model"]=="M2" and r["split"]=="external"):.4f}**. '
            'Không chọn riêng seed tốt nhất; số lượt nhỏ chưa đủ để khẳng định tính ổn định tổng quát.'))
    for name in ('M1', 'M2', 'M3'):
        test, external = scores[name, 'test'], scores[name, 'external']
        rows.append((f'Chuyển nguồn — {name}',
            f'Dice giảm từ **{test["dice_mean"]:.4f}** xuống **{external["dice_mean"]:.4f}** '
            f'(**{100*(test["dice_mean"]-external["dice_mean"]):.2f} điểm %**). '
            'Chênh lệch giữa hai tập mô tả chuyển nguồn, không xác định nguyên nhân gây lỗi.'))
    ablation_keys = {(name, 42, split) for name in ('M2', 'A1', 'L1', 'L3') for split in ('test', 'external')}
    if ablation_keys <= per_run.keys():
        m2t, l1t = per_run['M2', 42, 'test'], per_run['L1', 42, 'test']
        rows.append(('Đối chiếu Dice và IoU',
            f'Test seed 42: L1 có Dice **{l1t["dice"]:.4f}** so với M2 **{m2t["dice"]:.4f}**, '
            f'IoU tương ứng **{l1t["iou"]:.4f}** và **{m2t["iou"]:.4f}**. '
            'Hai metric liên hệ phi tuyến theo từng ảnh; lấy trung bình có thể đổi thứ hạng. '
            'Chênh lệch Dice nhỏ không đủ để kết luận L1 tốt hơn M2.'))
        m2e, a1e, l3e = (per_run[name, 42, 'external'] for name in ('M2', 'A1', 'L3'))
        rows.append(('Pretraining — seed 42',
            f'ClinicDB: M2 − A1 = **{100*(m2e["dice"]-a1e["dice"]):+.2f} điểm % Dice**; '
            f'Precision **{m2e["precision"]:.4f} / {a1e["precision"]:.4f}**, '
            f'Recall **{m2e["recall"]:.4f} / {a1e["recall"]:.4f}**. '
            'Đọc cùng các metric để đánh giá tác dụng pretraining ở lượt này; chỉ có một seed.'))
        rows.append(('Tversky — seed 42',
            f'ClinicDB: Recall L3/M2 **{l3e["recall"]:.4f} / {m2e["recall"]:.4f}**, '
            f'Precision **{l3e["precision"]:.4f} / {m2e["precision"]:.4f}**, '
            f'Dice **{l3e["dice"]:.4f} / {m2e["dice"]:.4f}**. '
            'Cần đọc đây là đánh đổi bỏ sót/dự đoán thừa trong các kết quả đã thử.'))
    sizes = {(r['model'], r['split'], r['size_group']): r for r in report['by_size']}
    key = ('M3', 'external', 'small')
    if key in sizes:
        small = sizes[key]
        total = scores['M3', 'external']['images_per_seed']
        rows.append(('Kích thước polyp',
            f'Nhóm nhỏ chiếm **{small["images_per_seed"]}/{total} ảnh ClinicDB**; M3 có Dice '
            f'**{small["dice_mean"]:.4f}** ở nhóm này. Đây là tỷ lệ diện tích mask, không phải kích thước vật lý; '
            'không suy ra chất lượng chỉ phụ thuộc kích thước.'))
    sam = {(r['strategy'], r['split']): r for r in report['sam_summary']}
    if {('S1', 'test'), ('S2', 'test'), ('S1', 'external'), ('S2', 'external')} <= sam.keys():
        rows.append(('SAM với oracle prompt',
            f'S2 đạt Dice **{sam["S2", "test"]["dice"]:.4f}** trên test và '
            f'**{sam["S2", "external"]["dice"]:.4f}** trên ClinicDB; S1 tương ứng '
            f'**{sam["S1", "test"]["dice"]:.4f}**, **{sam["S1", "external"]["dice"]:.4f}**. '
            'Box hữu ích trong các lượt này; SAM có gợi ý từ nhãn nên không xếp hạng trực tiếp với M1/M2/M3.'))
    markdown = '| Nội dung | Nhận xét từ kết quả đã lưu |\n| --- | --- |\n' + '\n'.join(f'| {title} | {text} |' for title, text in rows)
    (report['directory'] / 'findings.md').write_text(markdown + '\n', encoding='utf-8')
    return markdown


def plot_final_summary(report):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for axis, metric in zip(axes, ('dice', 'iou')):
        for split, offset, color in (('test', -.18, '#1768ac'), ('external', .18, '#e67700')):
            rows = [r for r in report['aggregate'] if r['split'] == split]
            positions = [list(report['lock']['configs']).index(r['model']) for r in rows]
            axis.bar(np.array(positions) + offset, [r[f'{metric}_mean'] for r in rows], width=.34,
                yerr=[r[f'{metric}_std'] or 0 for r in rows], label=split, color=color, capsize=3)
        labels = []
        for name in report['lock']['configs']:
            seeds = next((r['seed_count'] for r in report['aggregate'] if r['model'] == name), 0)
            labels.append(f'{name}\nn={seeds}')
        axis.set_xticks(range(len(labels)), labels)
        axis.set(ylabel=metric.title(), ylim=(0, 1.05), title=f'{metric.title()} | all available seeds')
        axis.legend()
    figure.suptitle('Available results | n: training seeds | bars compare different seed budgets; use controlled tables')
    path = report['figures'] / 'overview.png'
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_final_size_groups(report):
    import matplotlib.pyplot as plt
    path = report['directory'] / 'by_size.csv'
    if not path.exists():
        return None
    import csv
    with path.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    groups = ('small', 'medium', 'large')
    for axis, split in zip(axes, ('test', 'external')):
        for name in report['lock']['configs']:
            selected = {r['size_group']: r for r in rows if r['model'] == name and r['split'] == split}
            values = [float(selected[g]['dice_mean']) if g in selected else float('nan') for g in groups]
            axis.plot(range(3), values, marker='o', label=name)
        axis.set_xticks(range(3), groups)
        axis.set(title=split, ylabel='Dice (mean across available seeds)', ylim=(0, 1.03))
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    figure.suptitle('Size groups use training tertiles; see tables for image/seed counts')
    output = report['figures'] / 'size_groups.png'
    figure.savefig(output, dpi=150)
    plt.close(figure)
    return output


def plot_final_examples(project_root, report, split, group='architecture'):
    """Same images across models; native masks only, no forward pass."""
    import matplotlib.pyplot as plt
    root = Path(project_root)
    seed = report['lock']['plan']['example_seed']
    names = GROUPS[group]
    if not all((name, seed) in report['results'] for name in names):
        return None
    by_model = {name: {r['image_id']: r for r in report['results'][name, seed]['rows'] if r['split'] == split} for name in names}
    ids = sorted(by_model[names[0]])
    scores = {key: [float(by_model[name][key]['dice']) for name in names] for key in ids}
    selected = list(dict.fromkeys(sorted(ids, key=lambda key: (mean(scores[key]), key))[:2]
        + sorted(ids, key=lambda key: (-mean(scores[key]), key))[:2]
        + sorted(ids, key=lambda key: (-(max(scores[key])-min(scores[key])), key))[:2]))
    figure, axes = plt.subplots(len(selected), len(names)+2, figsize=(3.2*(len(names)+2), 3*len(selected)),
                                squeeze=False, layout='constrained')
    review = []
    for index, key in enumerate(selected):
        dataset, filename = key.split('/')
        with Image.open(root / 'data' / dataset / 'images' / filename) as source:
            rgb = np.array(source.convert('RGB'))
        with Image.open(root / 'data' / dataset / 'masks' / filename) as source:
            target = np.array(source.convert('L')) > 127
        masks, titles = [None, target], [Path(key).name, 'Ground truth']
        for name in names:
            row = by_model[name][key]
            with Image.open(report['results'][name, seed]['directory'] / row['mask_path']) as source:
                masks.append(np.array(source) > 127)
            titles.append(f'{name} | D {float(row["dice"]):.3f} | I {float(row["iou"]):.3f}')
            review.append({'split': split, 'group': group, 'model': name, 'seed': seed, 'image_id': key,
                'dice': row['dice'], 'iou': row['iou'], 'precision': row['precision'], 'recall': row['recall'],
                'size_group': row['size_group'], 'error_tags': '', 'comment': ''})
        for axis, mask, title in zip(axes[index], masks, titles):
            shown = rgb.copy()
            if mask is not None:
                if mask.shape != target.shape:
                    raise ValueError('Final prediction shape differs from original')
                shown[mask] = (shown[mask]*.55 + np.array([255, 0, 0])*.45).astype(np.uint8)
            axis.imshow(shown)
            axis.set_title(title, fontsize=8)
            axis.axis('off')
    figure.suptitle(f'{group} | {split} | seed {seed} | lowest/highest mean Dice and largest disagreement')
    path = report['figures'] / f'{split}_{group}_examples.png'
    figure.savefig(path, dpi=135)
    plt.close(figure)
    review_path = report['directory'] / f'{split}_{group}_error_review.csv'
    if not review_path.exists():
        save_csv(review_path, tuple(review[0]), review)
    return path


def plot_final_curves(project_root, lock):
    """Recorded train/validation curves per architecture/seed; never train again."""
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 3, figsize=(13, 11), layout='constrained')
    found = False
    for index, name in enumerate(('M1', 'M2', 'M3')):
        for seed in lock['plan']['seeds']:
            directory, summary = select_run(project_root, lock, name, seed)
            if directory is None:
                continue
            found = True
            epochs = [int(row['epoch']) for row in summary['history']]
            for axis, (metric, title) in zip(axes[index], (('loss', 'Loss'), ('dice', 'Dice'), ('iou', 'IoU'))):
                color = plt.get_cmap('tab10')(lock['plan']['seeds'].index(seed))
                for subset, style in (('train', '--'), ('val', '-')):
                    axis.plot(epochs, [float(row[f'{subset}_{metric}']) for row in summary['history']],
                              style, color=color, label=f'{subset} seed {seed}', alpha=.8)
                axis.set(title=f'{name} | {title}', xlabel='Epoch')
                axis.grid(alpha=.2)
                axis.legend(fontsize=7)
    if not found:
        plt.close(figure)
        return None
    figure.suptitle('Recorded histories | train: augmented 256px valid region; validation: original resolution')
    path = Path(project_root) / 'results/figures' / f'final_{lock["lock_id"][:12]}' / 'architecture_learning_curves.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path
