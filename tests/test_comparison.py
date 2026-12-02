import csv
import hashlib
import json
import unittest

import yaml

from src.comparison import (compare_saved_runs, find_completed_run, find_validation_run,
                            run_metrics_table, load_run_summary, ablation_table, select_completed_runs)
from test_data_preparation import temporary_workspace


def saved_run(root, experiment, name, split='splits', status='complete', mismatched=False):
    split_root = root / 'splits'
    split_root.mkdir(exist_ok=True)
    names = ('kvasir_train.txt', 'kvasir_val.txt', 'kvasir_test.txt', 'clinicdb_external.txt')
    for filename in names:
        path = split_root / filename
        if not path.exists():
            path.write_text(filename + '\n', encoding='utf-8')
    hashes = {filename: hashlib.sha256((split_root / filename).read_bytes()).hexdigest() for filename in names}
    if mismatched:
        hashes['kvasir_train.txt'] = '0' * 64
    directory = root / 'results' / experiment / name
    directory.mkdir(parents=True)
    model = {'name': 'unet' if experiment == 'M1' else 'segformer' if experiment == 'M3' else 'pretrained_unet'}
    if experiment != 'M1':
        model['encoder_weights'] = 'imagenet' if experiment in ('M2', 'M3') else None
    config = {'seed': 42, 'model': model, 'data': {}, 'loader': {},
              'training': {}, 'evaluation': {}}
    if split != 'splits':
        config['data']['split_dir'] = split
    metadata = {'mode': 'full', 'status': status, 'run_id': name,
                'seed': 42, 'best_epoch': 1, 'epochs_completed': 1,
                'best_dice': .85, 'parameters': 100, 'elapsed_seconds': 60,
                'counts': {'train': 700, 'val': 2},
                'split_sha256': hashes,
                'model_provenance': None,
                'review_status': {'ready_for_final_reporting': not mismatched}}
    if experiment != 'M1':
        metadata['experiment_id'] = experiment
    if split != 'splits':
        metadata['split_directory'] = split
    (directory / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    (directory / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    with (directory / 'best_val_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_id', 'dice', 'iou'])
        writer.writerows([['image-a', .8, .7], ['image-b', .9, .8]])
    with (directory / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'train_loss', 'val_loss'])
        writer.writerow([1, .1, .2])
    return directory


class ComparisonTests(unittest.TestCase):
    def test_validation_selection_keeps_seed42_after_repeated_training(self):
        with temporary_workspace() as root:
            reference = saved_run(root, 'M2', '20260101_reference')
            repeated = saved_run(root, 'M2', '20260102_seed44')
            for filename in ('metadata.json', 'config.yaml'):
                path = repeated / filename
                value = json.loads(path.read_text()) if filename.endswith('json') else yaml.safe_load(path.read_text())
                value['seed'] = 44
                path.write_text(json.dumps(value) if filename.endswith('json') else yaml.safe_dump(value))
            self.assertEqual(find_completed_run(root, 'M2'), repeated)
            self.assertEqual(find_validation_run(root, 'M2'), reference)
            self.assertEqual(select_completed_runs(root, ('M2',))['M2'], reference)
            self.assertEqual(find_validation_run(root, 'M2', run_dir=repeated), repeated)

    def test_locked_validation_view_checks_small_artifacts_without_weights(self):
        with temporary_workspace() as root:
            reference = saved_run(root, 'M2', '20260101_reference')
            saved_run(root, 'M2', '20260102_newer_seed42')
            (root / 'configs').mkdir()
            pinned = {'path': reference.relative_to(root).as_posix(),
                      'sha256': {name: hashlib.sha256((reference / name).read_bytes()).hexdigest()
                                 for name in ('config.yaml', 'metadata.json', 'history.csv', 'best_val_metrics.csv')}}
            lock = {'plan': {'single_seed': 42}, 'initial_runs': {'M2/42': pinned}}
            lock['lock_id'] = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
            path = root / 'configs/evaluation_lock.json'
            path.write_text(json.dumps(lock))
            self.assertEqual(find_validation_run(root, 'M2'), reference)
            (reference / 'history.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Locked validation artifact changed'):
                find_validation_run(root, 'M2')
            (reference / 'history.csv').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'Restore results.zip'):
                find_validation_run(root, 'M2')
            lock['plan']['single_seed'] = 44
            path.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, 'lock checksum changed'):
                find_validation_run(root, 'M2')

    def test_corrupted_metrics_history_and_counts_are_rejected(self):
        with temporary_workspace() as root:
            run = saved_run(root, 'M2', 'current')
            originals = {name: (run / name).read_bytes() for name in
                         ('best_val_metrics.csv', 'metadata.json', 'history.csv')}
            bad_cases = [
                ('best_val_metrics.csv', b'image_id,dice,iou\na,nan,0.5\nb,0.9,0.8\n'),
                ('best_val_metrics.csv', b'image_id,dice,iou\na,1.2,0.5\nb,0.9,0.8\n'),
                ('best_val_metrics.csv', b'image_id,dice,iou\na,0.8,0.7\n'),
                ('history.csv', b'epoch,train_loss,val_loss\n2,0.1,0.2\n'),
            ]
            for filename, payload in bad_cases:
                with self.subTest(filename=filename, payload=payload):
                    (run / filename).write_bytes(payload)
                    with self.assertRaises(ValueError):
                        load_run_summary(run)
                    (run / filename).write_bytes(originals[filename])
            metadata = json.loads(originals['metadata.json'])
            metadata['best_dice'] = .99
            (run / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'metrics disagree'):
                load_run_summary(run)

    def test_ablation_rejects_uncontrolled_comparison_but_accepts_split_storage_alias(self):
        with temporary_workspace() as root:
            a1 = saved_run(root, 'A1', 'random', split='old-storage-name')
            m2 = saved_run(root, 'M2', 'imagenet')
            for directory, weights in ((a1, None), (m2, 'imagenet')):
                metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
                metadata['model_provenance'] = {'encoder_weights': weights,
                    'decoder_initial_sha256': 'a'*64, 'head_initial_sha256': 'b'*64}
                (directory / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            self.assertIn('**True**', ablation_table(a1, m2))
            path = a1 / 'metadata.json'
            metadata = json.loads(path.read_text(encoding='utf-8'))
            metadata['model_provenance']['head_initial_sha256'] = 'c'*64
            path.write_text(json.dumps(metadata), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'initial decoder/head'):
                ablation_table(a1, m2)

    def test_checksum_filter_ignores_different_data_and_incomplete_runs(self):
        with temporary_workspace() as root:
            expected = saved_run(root, 'M2', '20260101_current', split='previous-storage-location')
            old = saved_run(root, 'M2', '20260102_other_data', mismatched=True)
            saved_run(root, 'M2', '20260103_running', status='running')
            saved_run(root, 'A1', '20260102_other_data', mismatched=True)
            self.assertEqual(find_completed_run(root, 'M2'), expected)
            self.assertIsNone(find_completed_run(root, 'A1'))
            with self.assertRaises(ValueError):
                find_completed_run(root, 'M2', run_dir=old)
            with self.assertRaises(ValueError):
                find_completed_run(root, 'A1', run_dir=expected)

    def test_report_does_not_fill_missing_models_with_different_split_scores(self):
        with temporary_workspace() as root:
            saved_run(root, 'M1', '20260101_current')
            saved_run(root, 'M2', '20260102_other_m2', mismatched=True)
            saved_run(root, 'A1', '20260102_other_a1', mismatched=True)
            report = compare_saved_runs(root)
            self.assertIn('20260101_current', report)
            self.assertNotIn('20260102_other_m2', report)
            self.assertNotIn('20260102_other_a1', report)
            self.assertIn('A1, M2', report)
            self.assertTrue((root / 'results/tables/M1_M2_A1_validation.md').is_file())

    def test_report_respects_explicit_selection_and_uses_recorded_metrics(self):
        with temporary_workspace() as root:
            expected = saved_run(root, 'M2', '20260101_selected')
            saved_run(root, 'M2', '20260102_other')
            report = compare_saved_runs(root, run_dirs={'M2': expected})
            self.assertIn('20260101_selected', report)
            self.assertNotIn('20260102_other', report)
            table = run_metrics_table(expected)
            self.assertIn('| Validation Dice | 0.8500 |', table)
            self.assertIn('| Validation IoU | 0.7500 |', table)
            self.assertIn('| Số ảnh train / validation | 700 / 2 |', table)

    def test_m3_selection_and_architecture_table_keep_legacy_table_separate(self):
        with temporary_workspace() as root:
            expected = saved_run(root, 'M3', '20260101_complete')
            saved_run(root, 'M3', '20260102_other_split', mismatched=True)
            self.assertEqual(find_completed_run(root, 'M3'), expected)
            report = compare_saved_runs(root, experiments=('M1', 'M2', 'M3'))
            self.assertIn('| M3 | 20260101_complete |', report)
            self.assertNotIn('20260102_other_split', report)
            self.assertTrue((root / 'results/tables/M1_M2_M3_validation.md').is_file())
            self.assertFalse((root / 'results/tables/M1_M2_A1_validation.md').exists())


if __name__ == '__main__':
    unittest.main()
