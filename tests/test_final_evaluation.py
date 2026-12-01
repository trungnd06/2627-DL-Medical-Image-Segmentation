"""Final split lock, offline inference, seed accounting and report regeneration."""

import json
import importlib.util
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from PIL import Image

if importlib.util.find_spec('scipy') is None:
    raise unittest.SkipTest('Final evaluation requires the declared requirements-sam.txt environment')

from test_data_preparation import temporary_workspace
from src.datasets.audit import audit_fixed_splits
from src.datasets.common import file_sha256, save_csv
from src.evaluation_protocol import freeze_protocol, load_protocol, planned_pairs, select_run, size_group
from src.final_evaluation import evaluate_final, load_final_result, final_directory
from src.final_reporting import _aggregate, final_findings, final_report, plot_final_summary
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    (root / 'src/datasets').mkdir(parents=True)
    (root / 'README.md').touch()
    for parent in ('configs', 'src'):
        for path in (ROOT / parent).rglob('*'):
            if path.suffix in ('.py', '.yaml'):
                target = root / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
    (root / 'splits').mkdir()
    for name, text in {'kvasir_train.txt': 'a\nb\nc\n', 'kvasir_val.txt': 'd\n',
                       'kvasir_test.txt': 'e\n', 'clinicdb_external.txt': '1\n2\n'}.items():
        (root / 'splits' / name).write_text(text, encoding='utf-8')
    save_csv(root / 'splits/duplicate_review.csv', ['scope', 'decision'], [])
    manifest = {'datasets': {name: {'files_sha256': {}} for name in ('Kvasir-SEG', 'CVC-ClinicDB')}}
    ids = [f'Kvasir-SEG/{stem}.jpg' for stem in 'abcde'] + ['CVC-ClinicDB/1.png', 'CVC-ClinicDB/2.png']
    for key in ids:
        dataset, filename = key.split('/')
        for kind in ('images', 'masks'):
            path = root / 'data' / dataset / kind / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB' if kind == 'images' else 'L', (21, 9), 0 if filename == '2.png' else 'white').save(path)
            manifest['datasets'][dataset]['files_sha256'][f'{kind}/{filename}'] = file_sha256(path)
    (root / 'data/dataset_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    audit_fixed_splits(root, {key: {} for key in ids}, [], [])
    config = load_config(root / 'configs/unet.yaml')
    config['data'].update(image_size=[16, 16], mean=[0, 0, 0], std=[1, 1, 1])
    (root / 'configs/unet.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    run = root / 'results/M1/20260101_full_seed42'
    run.mkdir(parents=True)
    metadata = {'mode': 'full', 'status': 'complete', 'seed': 42, 'experiment_id': 'M1',
        'best_epoch': 1, 'epochs_completed': 1, 'best_dice': 1.0, 'counts': {'train': 3, 'val': 1},
        'review_status': {'ready_for_final_reporting': True}, 'parameters': 0, 'elapsed_seconds': 2,
        'split_sha256': {p.name: file_sha256(p) for p in (root / 'splits').glob('*.txt')}}
    (run / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    (run / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    save_csv(run / 'best_val_metrics.csv', ['image_id', 'dice', 'iou', 'precision', 'recall'],
        [{'image_id': 'Kvasir-SEG/d.jpg', 'dice': 1, 'iou': 1, 'precision': 1, 'recall': 1}])
    save_csv(run / 'history.csv', ['epoch', 'val_dice', 'val_iou', 'val_precision', 'val_recall'],
        [{'epoch': 1, 'val_dice': 1, 'val_iou': 1, 'val_precision': 1, 'val_recall': 1}])
    torch.save({'epoch': 1, 'mode': 'full', 'config': config, 'metadata': metadata,
                'model_state_dict': {}}, run / 'best.pt')
    return run


class Echo(torch.nn.Module):
    def forward(self, image):
        assert not self.training and not torch.is_grad_enabled()
        return image[:, :1] * 20 - 10


class FinalEvaluationTests(unittest.TestCase):
    def test_lock_is_immutable_and_train_only_thresholds_are_saved(self):
        with temporary_workspace() as root:
            fixture(root)
            lock = freeze_protocol(root)
            original = (root / 'configs/evaluation_lock.json').read_bytes()
            self.assertEqual(lock['size_thresholds'], [1., 1.])
            self.assertEqual(len(planned_pairs(lock)), 13)
            self.assertEqual(len(lock['initial_runs']), 1)
            self.assertEqual(freeze_protocol(root)['lock_id'], lock['lock_id'])
            self.assertEqual(original, (root / 'configs/evaluation_lock.json').read_bytes())
            config = load_config(root / 'configs/final_evaluation.yaml')
            config['seeds'] = [42]
            (root / 'configs/final_evaluation.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Locked'):
                load_protocol(root)
            self.assertEqual(original, (root / 'configs/evaluation_lock.json').read_bytes())

    def test_final_native_masks_empty_conventions_and_cache_do_not_repeat_forward(self):
        with temporary_workspace() as root:
            run = fixture(root)
            config = load_config(root / 'configs/final_evaluation.yaml')
            config['device'] = 'cpu'
            (root / 'configs/final_evaluation.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
            lock = freeze_protocol(root)
            with patch('src.final_evaluation.build_model', return_value=Echo()) as build:
                status = evaluate_final(root, models=['M1'])
                self.assertEqual(build.call_args.kwargs, {'pretrained': False})
            self.assertEqual(status['missing_training'], ['M1/43', 'M1/44'])
            result = load_final_result(root, lock, 'M1', 42)
            self.assertEqual(len(result['rows']), 3)
            for row in result['rows']:
                self.assertEqual(float(row['dice']), 1.)
                with Image.open(result['directory'] / row['mask_path']) as mask:
                    self.assertEqual(mask.size, (21, 9))
            empty = next(r for r in result['rows'] if r['image_id'].endswith('2.png'))
            self.assertEqual((float(empty['precision']), float(empty['recall'])), (0., 0.))
            with patch('src.final_evaluation.build_model', side_effect=AssertionError('No duplicate inference')):
                evaluate_final(root, models=['M1'])
                report = final_report(root)
                self.assertIn('1 seed', report['markdown'])
                self.assertTrue(report['missing'])
                self.assertFalse(report['sam_complete'])
                self.assertTrue(plot_final_summary(report).exists())
            # Pinned best weights cannot silently be replaced for another inference.
            (run / 'best.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                select_run(root, lock, 'M1', 42)
            (result['directory'] / 'per_image_metrics.csv').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'metrics changed'):
                load_final_result(root, lock, 'M1', 42)

    def test_run_choice_uses_seed_and_settings_not_test_score_or_latest_run(self):
        with temporary_workspace() as root:
            first = fixture(root)
            second = first.with_name('20260102_other_settings')
            shutil.copytree(first, second)
            metadata = json.loads((second / 'metadata.json').read_text())
            metadata['seed'] = 43
            (second / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            config = load_config(second / 'config.yaml')
            config['seed'] = 43
            config['training']['learning_rate'] = .01
            (second / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
            lock = freeze_protocol(root)
            self.assertIsNone(select_run(root, lock, 'M1', 43)[0])
            self.assertEqual(select_run(root, lock, 'M1', 42)[0], first)

    def test_seed_std_is_sample_std_not_pixel_or_image_std(self):
        rows = [{'model': 'M1', 'split': 'test', 'seed': seed, 'samples': 150,
                 **dict.fromkeys(('dice', 'iou', 'precision', 'recall'), value)}
                for seed, value in ((42, .6), (43, .8), (44, 1.))]
        result = _aggregate(rows, ('model', 'split'))[0]
        self.assertAlmostEqual(result['dice_mean'], .8)
        self.assertAlmostEqual(result['dice_std'], .2)
        self.assertIsNone(_aggregate(rows[:1], ('model', 'split'))[0]['dice_std'])
        self.assertEqual([size_group(v, [.1, .2]) for v in (0, .1, .1001, .2, .2001)],
                         ['empty', 'small', 'medium', 'medium', 'large'])

    def test_controlled_tables_use_shared_seeds_instead_of_mixing_seed_counts(self):
        with temporary_workspace() as root:
            fixture(root)
            lock = freeze_protocol(root)
            results = {}
            for name, seed in planned_pairs(lock):
                if seed == 44:
                    continue
                value = .8 if seed == 43 else .2
                rows = [{'split': split, 'image_id': split, 'size_group': 'large',
                         'target_empty': '0', 'prediction_empty': '0',
                         **dict.fromkeys(('dice', 'iou', 'precision', 'recall'), str(value))}
                        for split in ('test', 'external')]
                metadata = dict.fromkeys(('parameters', 'training_seconds', 'elapsed_seconds'), 1)
                metadata.update(dict.fromkeys(('checkpoint_sha256', 'training_hardware', 'hardware', 'precision'), 'fixture'))
                metadata.update(selected_epoch=1, peak_cuda_memory_mb=None, run_dir=f'results/{name}/{seed}')
                results[name, seed] = {'rows': rows, 'metadata': metadata}
            with patch('src.final_reporting.collect_final', return_value=(results, ['M1/44', 'M2/44', 'M3/44'])), \
                 patch('src.final_reporting.ablation_table') as pretraining, \
                 patch('src.final_reporting.loss_runs') as losses:
                report = final_report(root)
            import csv
            for name, seeds, m2_dice in (('architecture', '42,43', .5), ('pretraining', '42', .2), ('loss', '42', .2)):
                with (report['directory'] / f'{name}.csv').open(encoding='utf-8-sig') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual({r['seeds'] for r in rows}, {seeds})
                self.assertAlmostEqual(float(next(r['dice_mean'] for r in rows if r['model'] == 'M2')), m2_dice)
            self.assertEqual(pretraining.call_count, 1)
            self.assertEqual(losses.call_count, 1)
            findings = final_findings(report)
            self.assertIn('Đối chiếu Dice và IoU', findings)
            self.assertIn('M2 − A1 = **+0.00', findings)
            self.assertTrue((report['directory'] / 'findings.md').is_file())

    def test_interrupted_inference_is_preserved_and_can_be_retried(self):
        with temporary_workspace() as root:
            fixture(root)
            config = load_config(root / 'configs/final_evaluation.yaml')
            config['device'] = 'cpu'
            (root / 'configs/final_evaluation.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
            lock = freeze_protocol(root)
            with patch('src.final_evaluation.build_model', return_value=Echo()), \
                 patch.object(Echo, 'forward', side_effect=RuntimeError('interrupted')):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    evaluate_final(root, models=['M1'])
            directory = final_directory(root, lock) / 'M1/seed42'
            self.assertEqual(json.loads((directory / 'metadata.json').read_text())['status'], 'failed')
            with patch('src.final_evaluation.build_model', return_value=Echo()):
                evaluate_final(root, models=['M1'])
            self.assertEqual(load_final_result(root, lock, 'M1', 42)['metadata']['status'], 'complete')
            self.assertEqual(len(list(directory.parent.glob('seed42_failed_*'))), 1)

    def test_changed_checkpoint_epoch_and_source_are_rejected_without_final_scores(self):
        with temporary_workspace() as root:
            run = fixture(root)
            checkpoint = torch.load(run / 'best.pt', weights_only=True)
            checkpoint['epoch'] = 99
            torch.save(checkpoint, run / 'best.pt')
            lock = freeze_protocol(root)
            with patch('src.final_evaluation.build_model', side_effect=AssertionError('No model')):
                with self.assertRaisesRegex(ValueError, 'Best checkpoint'):
                    evaluate_final(root, models=['M1'])
            self.assertFalse((final_directory(root, lock) / 'M1/seed42/metadata.json').exists())
            path = root / 'src/metrics.py'
            path.write_text('# modified', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'implementation changed'):
                load_protocol(root)


if __name__ == '__main__':
    unittest.main()
