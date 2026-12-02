"""Publication summaries must agree with validated per-image results."""

import unittest

from src.datasets.common import save_csv
from src.final_reporting import load_report_tables, result_tables
from test_data_preparation import temporary_workspace


def recorded_results():
    models = ('M1', 'M2', 'M3', 'A1', 'L1', 'L2', 'L3')
    lock = {'lock_id': 'a' * 64, 'configs': dict.fromkeys(models),
            'plan': {'seeds': [42, 43, 44], 'single_seed': 42,
                     'repeat_models': ['M1', 'M2', 'M3'], 'splits': ['test', 'external']}}
    results = {}
    for model in models:
        for seed in ([42, 43, 44] if model in lock['plan']['repeat_models'] else [42]):
            rows = []
            for split in ('test', 'external'):
                for group, score in (('small', .6), ('large', .8)):
                    rows.append({'split': split, 'size_group': group,
                                 **dict.fromkeys(('dice', 'iou', 'precision', 'recall'), score + .01*(seed-42)),
                                 'target_empty': '0', 'prediction_empty': '0'})
            metadata = {'run_dir': f'results/{model}/seed{seed}', 'checkpoint_sha256': 'b'*64,
                        'selected_epoch': 10, 'parameters': 100, 'training_seconds': 60.,
                        'training_hardware': 'CPU', 'hardware': 'CPU', 'precision': 'float32',
                        'elapsed_seconds': 1., 'peak_cuda_memory_mb': None}
            results[model, seed] = {'metadata': metadata, 'rows': rows}
    return lock, results


class ReportAssetTests(unittest.TestCase):
    def test_seed_aggregation_and_single_seed_ablation_remain_separate(self):
        lock, results = recorded_results()
        tables = result_tables(results, lock['plan']['splits'])
        architecture = tables['architecture'][0]
        self.assertEqual(architecture['seeds'], '42,43,44')
        self.assertEqual(architecture['images_per_seed'], 2)
        self.assertAlmostEqual(architecture['dice_mean'], .71)
        self.assertAlmostEqual(architecture['dice_std'], .01)
        self.assertEqual(tables['pretraining'][0]['model'], 'A1')
        for row in tables['pretraining'] + tables['loss']:
            self.assertEqual(row['seeds'], '42')
            self.assertIsNone(row['dice_std'])

    def test_summary_edits_and_incomplete_results_are_rejected(self):
        lock, results = recorded_results()
        names = ('architecture', 'pretraining', 'loss', 'by_size', 'resources')
        tables = result_tables(results, lock['plan']['splits'])
        with temporary_workspace() as root:
            directory = root / 'results/tables' / f'final_{lock["lock_id"][:12]}'
            for name in names:
                rows = tables[name]
                save_csv(directory / f'{name}.csv', tuple(rows[0]), rows)
            self.assertEqual(load_report_tables(root, lock, results=results), {n: tables[n] for n in names})
            for name, column, value in (('architecture', 'dice_mean', .99),
                                        ('resources', 'selected_epoch', 200),
                                        ('by_size', 'images_per_seed', 99)):
                with self.subTest(table=name):
                    path = directory / f'{name}.csv'
                    original = path.read_bytes()
                    changed = [dict(row) for row in tables[name]]
                    changed[0][column] = value
                    save_csv(path, tuple(changed[0]), changed)
                    with self.assertRaisesRegex(ValueError, 'disagrees with validated predictions'):
                        load_report_tables(root, lock, results=results)
                    path.write_bytes(original)
            results.pop(('M3', 44))
            with self.assertRaisesRegex(ValueError, 'all planned'):
                load_report_tables(root, lock, results=results)


if __name__ == '__main__':
    unittest.main()
