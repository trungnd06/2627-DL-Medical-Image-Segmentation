"""Build publication tables and figures from the frozen, saved Step 9 results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from src.datasets.common import find_project_root, file_sha256
from src.evaluation_protocol import load_protocol, verified_pair
from src.final_reporting import collect_final


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def write_table(path, columns, records):
    content = ['\\begin{tabular}{' + columns + '}', '\\toprule']
    for index, record in enumerate(records):
        content.append(' & '.join(record) + r' \\')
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
    lock = load_protocol(root)
    results, missing = collect_final(root, lock)
    if missing:
        raise ValueError(f'Incomplete final results: {missing}')
    tables = root / 'results/tables' / f'final_{lock["lock_id"][:12]}'
    output = root / 'report/assets'
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / 'data/dataset_manifest.json').read_text(encoding='utf-8'))
    architecture = rows(tables / 'architecture.csv')
    index = {(r['model'], r['split']): r for r in architecture}
    metric = lambda r, k: f"${float(r[k + '_mean']):.4f} \\pm {float(r[k + '_std']):.4f}$"
    resources = rows(tables / 'resources.csv')
    records = [[r'Mô hình', r'Triệu tham số', r'Test Dice', r'Test IoU', r'ClinicDB Dice', r'ClinicDB IoU']]
    for model in ('M1', 'M2', 'M3'):
        params = int(next(r['parameters'] for r in resources if r['model'] == model)) / 1e6
        records.append([model, f'{params:.3f}', *[metric(index[model, split], key)
                       for split in ('test', 'external') for key in ('dice', 'iou')]])
    write_table(output / 'architecture.tex', 'lrrrrr', records)
    for name in ('pretraining', 'loss'):
        source = {(r['model'], r['split']): r for r in rows(tables / (name + '.csv'))}
        models = ('A1', 'M2') if name == 'pretraining' else ('M2', 'L1', 'L2', 'L3')
        records = [[r'Mã', r'Test D', r'Test I', r'Clinic D', r'Clinic I', r'Clinic P', r'Clinic R']]
        for model in models:
            records.append([model] + [f'{float(source[model, split][key+"_mean"]):.4f}'
                for split, key in (('test', 'dice'), ('test', 'iou'), ('external', 'dice'),
                                   ('external', 'iou'), ('external', 'precision'), ('external', 'recall'))])
        write_table(output / (name + '.tex'), 'lrrrrrr', records)
    sam = root / json.loads((root / 'results/final' / lock['lock_id'] / 'sam_selection.json').read_text())['run_dir']
    summaries = json.loads((sam / 'summary.json').read_text())
    records = [[r'Tập', r'Prompt', r'Dice', r'IoU']]
    for record in summaries:
        records.append(['Test' if record['split'] == 'test' else 'ClinicDB', record['strategy'],
                        f'{record["dice"]:.4f}', f'{record["iou"]:.4f}'])
    write_table(output / 'sam.tex', 'llrr', records)
    size = {(r['model'], r['size_group']): r for r in rows(tables / 'by_size.csv') if r['split'] == 'external'}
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
    figure, axes = plt.subplots(2, 2, figsize=(7, 4.5), layout='constrained')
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
            axis.set(xlabel='Epoch', title=title)
            axis.grid(alpha=.2)
    axes[0, 0].legend(ncol=2, fontsize=6)
    figure.savefig(output / 'learning_curves.pdf')
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(7, 2.4), layout='constrained')
    axis.set(xlim=(-.6, 8.6), ylim=(-.6, 3.35))
    axis.axis('off')
    channels = [32, 64, 128, 256, 512, 256, 128, 64, 32]
    positions = [(i, 2 - min(i, 8-i)*.5) for i in range(9)]
    for i, ((x, y), c) in enumerate(zip(positions, channels)):
        axis.text(x, y, f'{c}\n{256 // 2**min(i,8-i)} px', ha='center', va='center', fontsize=8,
                  bbox=dict(boxstyle='round,pad=.3', fc='#e7eff7' if i<4 else '#e4f2e9', ec='#506070'))
        if i:
            axis.annotate('', xy=(x-.32,y), xytext=(positions[i-1][0]+.32,positions[i-1][1]),
                          arrowprops=dict(arrowstyle='->', color='#506070'))
    for i in range(4):
        axis.annotate('', xy=(8-i-.1,positions[i][1]+.26), xytext=(i+.1,positions[i][1]+.26),
                      arrowprops=dict(arrowstyle='->', connectionstyle=f'arc3,rad={-.15-i*.07}', color='#b77730', lw=.9))
    axis.text(4, 3.2, 'Skip: concatenate encoder features with upsampled decoder features', ha='center', fontsize=8)
    axis.text(4,-.5, 'DoubleConv: 3x3 + ReLU, twice | down: max pool | up: 2x2 transposed conv | head: 1x1 -> logits', ha='center', fontsize=7)
    figure.savefig(output / 'unet_architecture.pdf')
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
            image = np.asarray(Image.open(source['images']).convert('RGB'))
            truth = np.asarray(Image.open(source['masks']).convert('L')) > 127
            axes[row,0].imshow(image)
            axes[row,0].set_title(f'{split} | {kind}', fontsize=8)
            axes[row,1].imshow(truth, cmap='gray', vmin=0, vmax=1)
            axes[row,1].set_title('Ground truth', fontsize=8)
            for column, model in enumerate(('M1','M2','M3'),2):
                item = maps[model][image_id]
                mask = np.asarray(Image.open(results[model,42]['directory'] / item['mask_path'])) > 0
                axes[row,column].imshow(mask,cmap='gray',vmin=0,vmax=1)
                axes[row,column].set_title(f'{model} D={float(item["dice"]):.3f}', fontsize=8)
            for axis in axes[row]:
                axis.axis('off')
    figure.savefig(output / 'examples.png', dpi=180)
    plt.close(figure)
    provenance = {'lock_id': lock['lock_id'], 'example_selection': selections,
        'table_inputs_sha256': {name: file_sha256(tables / name) for name in
                               ('architecture.csv','pretraining.csv','loss.csv','by_size.csv','resources.csv')},
        'figures_use_saved_masks_only': True}
    (output / 'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('Report assets:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    args = parser.parse_args()
    build_assets(find_project_root(args.project_root))
