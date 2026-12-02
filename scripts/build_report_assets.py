"""Build publication tables and figures from the frozen, saved Step 9 results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from src.datasets.common import find_project_root, file_sha256
from src.evaluation_protocol import load_protocol, verified_pair
from src.final_reporting import collect_final, load_report_tables
from src.sam_reporting import load_sam_run


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def write_table(path, columns, records):
    content = ['\\begin{tabular}{' + columns + '}', '\\toprule']
    for index, record in enumerate(records):
        content.append(' & '.join(map(str, record)) + r' \\')
        if index == 0:
            content.append(r'\midrule')
    path.write_text('\n'.join(content + [r'\bottomrule', r'\end{tabular}', '']), encoding='utf-8', newline='\n')


def build_assets(project_root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    root = Path(project_root).resolve()
    diagram = root / 'report/assets/unet_architecture.png'
    if not diagram.is_file():
        raise FileNotFoundError(f'Missing report illustration: {diagram}. Restore it from the repository.')
    lock = load_protocol(root)
    results, missing = collect_final(root, lock)
    if missing:
        raise ValueError(f'Incomplete final results: {missing}')
    validated = load_report_tables(root, lock, results=results)
    receipt = json.loads((root / 'results/final' / lock['lock_id'] / 'sam_selection.json').read_text(encoding='utf-8'))
    if receipt['lock_id'] != lock['lock_id']:
        raise ValueError('SAM receipt belongs to another protocol')
    sam = load_sam_run(root, receipt['run_dir'])
    if sam['metadata']['splits'] != lock['plan']['splits']:
        raise ValueError('Report requires SAM results for both final splits')
    tables = root / 'results/tables' / f'final_{lock["lock_id"][:12]}'
    output = root / 'report/assets'
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / 'data/dataset_manifest.json').read_text(encoding='utf-8'))
    architecture = validated['architecture']
    index = {(r['model'], r['split']): r for r in architecture}
    metric = lambda r, k: f"${float(r[k + '_mean']):.4f} \\pm {float(r[k + '_std']):.4f}$"
    resources = validated['resources']
    records = [[r'Mô hình', r'Triệu tham số', r'Test Dice', r'Test IoU', r'ClinicDB Dice', r'ClinicDB IoU']]
    for model in ('M1', 'M2', 'M3'):
        params = int(next(r['parameters'] for r in resources if r['model'] == model)) / 1e6
        records.append([model, f'{params:.3f}', *[metric(index[model, split], key)
                       for split in ('test', 'external') for key in ('dice', 'iou')]])
    write_table(output / 'architecture.tex', 'lrrrrr', records)
    for name in ('pretraining', 'loss'):
        source = {(r['model'], r['split']): r for r in validated[name]}
        models = ('A1', 'M2') if name == 'pretraining' else ('M2', 'L1', 'L2', 'L3')
        records = [[r'Mã', r'Tập', r'D', r'I', r'P', r'R']]
        for model in models:
            for split, label in (('test', 'Test'), ('external', 'Clinic')):
                records.append([model, label] + [f'{source[model, split][key+"_mean"]:.4f}'
                    for key in ('dice', 'iou', 'precision', 'recall')])
        write_table(output / (name + '.tex'), 'llrrrr', records)
    summaries = sam['summary']
    records = [[r'Tập', r'Prompt', r'Dice', r'IoU']]
    for record in summaries:
        records.append(['Test' if record['split'] == 'test' else 'ClinicDB', record['strategy'],
                        f'{record["dice"]:.4f}', f'{record["iou"]:.4f}'])
    write_table(output / 'sam.tex', 'llrr', records)
    size = {(r['model'], r['size_group']): r for r in validated['by_size'] if r['split'] == 'external'}
    records = [['Nhóm', '$n$', 'M1', 'M2', 'M3']]
    for label, key in (('Nhỏ', 'small'), ('Vừa', 'medium'), ('Lớn', 'large')):
        records.append([label, size['M1', key]['images_per_seed']] +
                       [f'{float(size[model,key]["dice_mean"]):.4f}' for model in ('M1', 'M2', 'M3')])
    write_table(output / 'sizes.tex', 'lrrrr', records)
    records = [['Mã', 'Seed', 'Epoch', 'Train/phút', 'Eval/giây']]
    for r in resources:
        records.append([r['model'], r['seed'], r['selected_epoch'], f'{float(r["training_seconds"])/60:.2f}', f'{float(r["elapsed_seconds"]):.2f}'])
    write_table(output / 'resources.tex', 'lrrrr', records)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
    figure, axes = plt.subplots(4, 1, figsize=(3.3, 5.3), layout='constrained')
    for model, color in zip(('M1', 'M2', 'M3'), ('#3b6e9b', '#d98936', '#39836b')):
        directory = root / results[model, 42]['metadata']['run_dir']
        history = rows(directory / 'history.csv')
        epoch = [int(r['epoch']) for r in history]
        for axis, key, title in zip(axes.flat, ('loss', 'dice', 'iou', 'learning_rate'),
                                    ('BCE + soft Dice', 'Dice', 'IoU', 'Learning rate')):
            if key == 'learning_rate':
                axis.plot(epoch, [float(r[key]) for r in history], color=color, label=model)
                axis.set_yscale('log')
            else:
                for split, style in (('train', '--'), ('val', '-')):
                    axis.plot(epoch, [float(r[f'{split}_{key}']) for r in history], style,
                              color=color, linewidth=1.15, label=f'{model} {split}')
            axis.set_xlabel('Epoch', fontsize=7)
            axis.set_title(title, fontsize=8)
            axis.tick_params(labelsize=7)
            axis.grid(alpha=.2)
    axes[0].legend(ncol=2, fontsize=6)
    figure.savefig(output / 'learning_curves.pdf')
    plt.close(figure)
    figure, axes = plt.subplots(4, 5, figsize=(8, 7), layout='constrained')
    selections = []
    for split in ('test', 'external'):
        maps = {model: {r['image_id']: r for r in results[model,42]['rows'] if r['split']==split}
                for model in ('M1','M2','M3')}
        ids = sorted(maps['M1'], key=lambda key: (mean(float(maps[m][key]['dice']) for m in maps), key))
        for kind, image_id in (('low', ids[0]), ('high', ids[-1])):
            selections.append({'split':split, 'selection':kind, 'image_id':image_id})
            row = len(selections)-1
            source = verified_pair(root, split, Path(image_id).stem, manifest)
            with Image.open(source['images']) as stream:
                image = np.asarray(stream.convert('RGB'))
            with Image.open(source['masks']) as stream:
                truth = np.asarray(stream.convert('L')) > 127
            axes[row,0].imshow(image)
            axes[row,0].set_title(f'{split} | {kind}', fontsize=8)
            axes[row,1].imshow(truth, cmap='gray', vmin=0, vmax=1)
            axes[row,1].set_title('Ground truth', fontsize=8)
            for column, model in enumerate(('M1','M2','M3'),2):
                item = maps[model][image_id]
                with Image.open(results[model,42]['directory'] / item['mask_path']) as stream:
                    mask = np.asarray(stream) > 0
                axes[row,column].imshow(mask,cmap='gray',vmin=0,vmax=1)
                axes[row,column].set_title(f'{model} D={float(item["dice"]):.3f}', fontsize=8)
            for axis in axes[row]:
                axis.axis('off')
    figure.savefig(output / 'examples.png', dpi=180)
    plt.close(figure)
    provenance = {'lock_id': lock['lock_id'], 'example_selection': selections,
        'table_inputs_sha256': {name: file_sha256(tables / name) for name in
                               ('architecture.csv','pretraining.csv','loss.csv','by_size.csv','resources.csv')},
        'figures_use_saved_masks_only': True,
        'architecture_figure': {'path': diagram.relative_to(root).as_posix(),
                                'sha256': file_sha256(diagram), 'source': 'User-provided illustration'}}
    (output / 'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('Report assets:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    args = parser.parse_args()
    build_assets(find_project_root(args.project_root))
