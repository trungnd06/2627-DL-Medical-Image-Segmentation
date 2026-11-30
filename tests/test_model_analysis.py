"""Paired validation reports must use train-defined groups and verified masks."""

import csv
import json
import unittest
from unittest.mock import patch

import yaml
from PIL import Image

from test_comparison import saved_run
from test_data_preparation import temporary_workspace
from src.datasets.common import file_sha256
from src.model_analysis import analyze_architecture_runs, architecture_runs
from src.visualization import plot_architecture_curves, save_architecture_predictions


def analysis_fixture(root):
    (root / 'splits').mkdir()
    for name, ids in (('kvasir_train.txt', '0\n1\n2\n'), ('kvasir_val.txt', '3\n4\n5\n6\n'),
                      ('kvasir_test.txt', '7\n'), ('clinicdb_external.txt', '1\n')):
        (root / 'splits' / name).write_text(ids, encoding='utf-8')
    manifest = {'datasets': {'Kvasir-SEG': {'files_sha256': {}}}}
    # Train areas .1/.3/.5; validation includes empty and large masks. Do not
    # create test masks: analysis must succeed without ever reading test data.
    for index, count in enumerate((10, 30, 50, 0, 10, 30, 90)):
        path = root / f'data/Kvasir-SEG/masks/{index}.jpg'
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new('L', (10, 10))
        image.putdata([255] * count + [0] * (100 - count))
        image.save(path, format='PNG')
        manifest['datasets']['Kvasir-SEG']['files_sha256'][f'masks/{index}.jpg'] = file_sha256(path)
    (root / 'data/dataset_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    runs = {}
    for name, dice in (('M1', (.1, .4, .6, .7)), ('M2', (.2, .5, .7, .8)), ('M3', (.3, .8, .6, .9))):
        run = saved_run(root, name, '20260101_complete')
        config = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
        config['data']['mask_threshold'] = 127
        (run / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
        with (run / 'best_val_metrics.csv').open('w', newline='', encoding='utf-8') as source:
            writer = csv.writer(source)
            writer.writerow(['image_id', 'dice', 'iou'])
            writer.writerows((f'Kvasir-SEG/{i}.jpg', value, value/(2-value)) for i, value in zip(range(3, 7), dice))
        average_dice = sum(dice)/len(dice)
        average_iou = sum(value/(2-value) for value in dice)/len(dice)
        metadata = json.loads((run / 'metadata.json').read_text(encoding='utf-8'))
        metadata['counts']['val'] = len(dice)
        metadata['best_dice'] = average_dice
        (run / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
        (run / 'history.csv').write_text('epoch,train_loss,val_loss,val_dice,val_iou,learning_rate\n'
                                         f'1,1,1,{average_dice},{average_iou},0.0001\n', encoding='utf-8')
        runs[name] = run
    return runs


class ModelAnalysisTests(unittest.TestCase):
    def test_groups_paired_deltas_examples_and_plot_use_only_validation(self):
        with temporary_workspace() as root:
            runs = analysis_fixture(root)
            result = analyze_architecture_runs(root, runs)
            self.assertAlmostEqual(result['size_thresholds'][0], .23333333333333334)
            self.assertAlmostEqual(result['size_thresholds'][1], .3666666666666667)
            self.assertEqual([r['size_group'] for r in result['per_image']], ['empty', 'small', 'medium', 'large'])
            self.assertIn('| M3 − M2 | +10.00 |', result['markdown'])
            self.assertEqual(len(result['example_ids']), len(set(result['example_ids'])))
            self.assertTrue(set(result['example_ids']) <= {f'Kvasir-SEG/{i}.jpg' for i in range(3, 7)})
            self.assertTrue(plot_architecture_curves(root, runs).is_file())
            self.assertTrue((root / 'results/tables/M1_M2_M3_validation_per_image.csv').is_file())
            # Different optimizer/schedule/seed conditions cannot silently enter
            # the detailed comparison, even when split checksums happen to match.
            config_path = runs['M3'] / 'config.yaml'
            config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
            config['seed'] = 43
            config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'settings differ'):
                architecture_runs(root, runs)

    def test_incomplete_image_metrics_and_changed_masks_are_rejected(self):
        with temporary_workspace() as root:
            runs = analysis_fixture(root)
            path = root / 'data/Kvasir-SEG/masks/0.jpg'
            path.write_bytes(b'changed source')
            with self.assertRaisesRegex(ValueError, 'Mask checksum changed'):
                analyze_architecture_runs(root, runs)
            csv_path = runs['M3'] / 'best_val_metrics.csv'
            csv_path.write_text('image_id,dice,iou\nwrong,1,1\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                architecture_runs(root, runs)

    def test_same_image_overlays_restore_geometry_without_network(self):
        import torch
        from src.utils import load_config
        from pathlib import Path
        from torch import nn
        with temporary_workspace() as root:
            runs = analysis_fixture(root)
            (root / 'README.md').touch()
            (root / 'src/datasets').mkdir(parents=True)
            config = load_config(Path(__file__).resolve().parents[1] / 'configs/segformer.yaml')
            for name, run in runs.items():
                saved = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
                for key in ('data', 'loader', 'training', 'evaluation'):
                    saved[key] = config[key]
                (run / 'config.yaml').write_text(yaml.safe_dump(saved), encoding='utf-8')
            for i in range(7):
                folder = root / 'data/Kvasir-SEG/images'
                folder.mkdir(exist_ok=True)
                Image.new('RGB', (10, 10), 'white').save(folder / f'{i}.jpg')
            class ConstantModel(nn.Module):
                def forward(self, x):
                    return torch.zeros_like(x[:, :1])
            with patch('src.model_analysis.load_checkpoint_model', side_effect=lambda *args: ConstantModel()) as loader:
                path = save_architecture_predictions(root, runs, ['Kvasir-SEG/3.jpg', 'Kvasir-SEG/6.jpg'])
            self.assertEqual(loader.call_count, 3)
            self.assertEqual(Image.open(path).size, (1300, 500))


if __name__ == '__main__':
    unittest.main()
