"""Render README charts and an animated flow from saved predictions; no model inference."""

import argparse
import json
from pathlib import Path

from src.datasets.common import file_sha256, find_project_root


def build_assets(project_root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    from src.evaluation_protocol import load_protocol, verified_pair
    from src.final_reporting import collect_final, load_report_tables

    root = Path(project_root).resolve()
    lock = load_protocol(root)
    results, missing = collect_final(root, lock)
    if missing:
        raise ValueError(f'Incomplete final results: {missing}')
    validated = load_report_tables(root, lock, results=results, names=('architecture',))
    selection = json.loads((root / 'report/assets/provenance.json').read_text(encoding='utf-8'))
    if selection['lock_id'] != lock['lock_id']:
        raise ValueError('README example selection belongs to another protocol')
    chosen = next(r for r in selection['example_selection'] if r['split']=='test' and r['selection']=='high')
    result = results['M1', 42]
    record = next(r for r in result['rows'] if r['image_id']==chosen['image_id'] and r['split']=='test')
    manifest = json.loads((root / 'data/dataset_manifest.json').read_text(encoding='utf-8'))
    pair = verified_pair(root, 'test', Path(chosen['image_id']).stem, manifest)
    destination = root / 'docs/assets'
    destination.mkdir(parents=True, exist_ok=True)
    source = root / 'results/tables' / f'final_{lock["lock_id"][:12]}' / 'architecture.csv'
    records = {(r['model'], r['split']): r for r in validated['architecture']}
    colors = ['#6385bb', '#b57b45', '#228e80']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), layout='constrained')
    figure.set_facecolor('#f7f9fb')
    for axis, split, title in zip(axes, ('test', 'external'), ('Kvasir-SEG · test / 150 ảnh', 'CVC-ClinicDB · external / 612 ảnh')):
        data = [records[model, split] for model in ('M1', 'M2', 'M3')]
        scores = [float(r['dice_mean']) for r in data]
        errors = [float(r['dice_std']) for r in data]
        bars = axis.bar(range(3), scores, yerr=errors, color=colors, width=.54, capsize=4,
                        error_kw={'elinewidth': 1.1, 'ecolor': '#314252'}, zorder=3)
        axis.set_facecolor('#f7f9fb')
        axis.set(ylim=(0, 1.03), ylabel='Dice', title=title)
        axis.set_xticks(range(3), ['M1\nU-Net', 'M2\nU-Net pretrained', 'M3\nSegFormer-B0'])
        axis.grid(axis='y', color='#dde4ec', linewidth=.7, zorder=0)
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.spines['bottom'].set_color('#c9d5df')
        axis.tick_params(axis='both', length=0, labelcolor='#405367')
        for bar, score, error in zip(bars, scores, errors):
            axis.text(bar.get_x()+bar.get_width()/2, score+error+.025, f'{score:.4f}',
                      ha='center', va='bottom', fontsize=11, weight='bold', color='#243b4c')
    figure.suptitle('Dice trung bình ± độ lệch chuẩn giữa seed 42 / 43 / 44', fontsize=11, color='#243b4c')
    figure.savefig(destination / 'results.png', dpi=120)
    plt.close(figure)

    with Image.open(pair['images']) as stream:
        original = np.asarray(stream.convert('RGB')).copy()
    with Image.open(result['directory'] / record['mask_path']) as stream:
        predicted = np.asarray(stream) > 0
    overlay = original.copy()
    overlay[predicted] = (.55*original[predicted]+.45*np.array([45,212,191])).astype(np.uint8)
    frames = []
    for active in range(3):
        figure, axes = plt.subplots(1, 3, figsize=(10.8, 4.4), gridspec_kw={'wspace': .07})
        figure.subplots_adjust(left=.025,right=.975,top=.76,bottom=.16)
        figure.set_facecolor('#101f30')
        figure.text(.025,.94,'IMAGE → MASK → OVERLAY', color='#ebf3f8',size=15,weight='bold')
        figure.text(.025,.87,'M1 · U-Net / seed 42 · Kvasir test', color='#a8bdcc',size=10)
        figure.text(.975,.94,f'Dice {float(record["dice"]):.4f}',ha='right',color='#7edcc9',size=13,weight='bold')
        for index, (axis, pixels, title) in enumerate(zip(axes, (original,predicted,overlay),
                                                     ('01  Ảnh RGB', '02  Mask dự đoán', '03  Overlay'))):
            axis.set_facecolor('#0a1421')
            axis.imshow(pixels, cmap='gray' if index==1 else None, aspect='equal', vmin=0, vmax=1 if index==1 else None)
            axis.set(xticks=[],yticks=[])
            axis.set_title(title,color='#91e8d6' if index==active else '#a8bdcc',fontsize=11,pad=13)
            for spine in axis.spines.values():
                spine.set(color='#45d4bb' if index==active else '#2c4054',linewidth=2 if index==active else .9)
            center = axis.get_position().x0 + axis.get_position().width / 2
            figure.text(center,.08,'●' if index==active else '○',ha='center',color='#45d4bb' if index==active else '#527086',fontsize=13)
        figure.text(.025,.025,'Minh họa từ kết quả đã lưu',color='#7c97ab',size=8)
        figure.canvas.draw()
        pixels = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
        frames.append(Image.fromarray(pixels))
        plt.close(figure)
    frames[-1].save(destination / 'segmentation-demo.png', optimize=True)
    palette = frames[0].quantize(colors=224)
    animated = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    animated[0].save(destination / 'segmentation-demo.gif',save_all=True,append_images=animated[1:],
                     duration=1700,loop=0,disposal=2,optimize=True)
    provenance = {'lock_id':lock['lock_id'],'model':'M1','seed':42,'image_id':record['image_id'],
                  'dice':float(record['dice']),'sample_selection':'test_high_mean_dice_from_report',
                  'prediction_sha256':record['mask_sha256'],'results_table_sha256':file_sha256(source),
                  'animation':'Highlights the display stages of a saved prediction; not a runtime measurement.'}
    (destination / 'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',
                                                encoding='utf-8',newline='\n')
    print(f'README figures: {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    args = parser.parse_args()
    build_assets(find_project_root(args.project_root))
