import csv
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiment_logging import SCALAR_COLUMNS, export_final_tensorboard, export_tensorboard
from test_comparison import saved_run
from test_data_preparation import temporary_workspace


def export_fixture(root):
    directory = saved_run(root, 'M2', '20260101_complete')
    row = {'epoch': 1, 'train_loss': .1, 'val_loss': .2,
           'train_dice': .9, 'val_dice': .85, 'train_iou': .8, 'val_iou': .75, 'learning_rate': .0001}
    with (directory / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return directory


class FakeWriter:
    instances = []

    def __init__(self, log_dir, filename_suffix):
        self.scalars = []
        self.instances.append(self)
        (Path(log_dir) / 'events.out.tfevents.test').write_bytes(b'fake writer output')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def add_scalar(self, tag, value, global_step):
        self.scalars.append((tag, value, global_step))

    def add_text(self, tag, value):
        self.provenance = value

    def flush(self):
        pass


class ExperimentLoggingTests(unittest.TestCase):
    def test_final_plan_exports_each_seed_and_reuses_existing_events(self):
        with temporary_workspace() as root:
            first = export_fixture(root)
            second = first.with_name('20260102_complete_seed43')
            shutil.copytree(first, second)
            lock = {'configs': {'M2': {}},
                    'plan': {'seeds': [42, 43], 'repeat_models': ['M2'], 'single_seed': 42}}
            with patch('src.evaluation_protocol.load_protocol', return_value=lock), \
                    patch('src.evaluation_protocol.select_run', side_effect=[(first, {}), (second, {})]), \
                    patch('src.experiment_logging._summary_writer', return_value=FakeWriter):
                exports = export_final_tensorboard(root)
            self.assertEqual([row['run_dir'] for row in exports], [first, second])
            with patch('src.experiment_logging._summary_writer', side_effect=AssertionError('Duplicate export')):
                cached = export_tensorboard(root, runs=[('M2', first), ('M2', second)])
            self.assertTrue(all(row['cached'] for row in cached))

    def test_missing_seed_fails_before_creating_events(self):
        with temporary_workspace() as root:
            first = export_fixture(root)
            lock = {'configs': {'M2': {}},
                    'plan': {'seeds': [42, 43], 'repeat_models': ['M2'], 'single_seed': 42}}
            with patch('src.evaluation_protocol.load_protocol', return_value=lock), \
                    patch('src.evaluation_protocol.select_run', side_effect=[(first, {}), (None, None)]):
                with self.assertRaisesRegex(FileNotFoundError, 'M2/seed43'):
                    export_final_tensorboard(root)
            self.assertFalse((root / 'logs/tensorboard').exists())

    def test_csv_steps_export_once_and_changed_inputs_are_not_silently_reused(self):
        with temporary_workspace() as root:
            directory = export_fixture(root)
            with patch('src.experiment_logging._summary_writer', return_value=FakeWriter):
                exports = export_tensorboard(root, models=('M2',))
            self.assertFalse(exports[0]['cached'])
            writer = FakeWriter.instances[-1]
            self.assertEqual(len(writer.scalars), len(SCALAR_COLUMNS))
            self.assertIn(('dice/validation', .85, 1), writer.scalars)
            self.assertIn('export time', writer.provenance)
            with patch('src.experiment_logging._summary_writer', side_effect=AssertionError('No duplicate export')):
                self.assertTrue(export_tensorboard(root, models=('M2',))[0]['cached'])
            history = directory / 'history.csv'
            history.write_text(history.read_text(encoding='utf-8').replace('0.85', '0.84'), encoding='utf-8')
            with self.assertRaises(FileExistsError):
                export_tensorboard(root, models=('M2',))

    def test_missing_optional_dependency_does_not_create_partial_export(self):
        with temporary_workspace() as root:
            export_fixture(root)
            with patch('src.experiment_logging.importlib.import_module', side_effect=ImportError('missing')):
                with self.assertRaisesRegex(RuntimeError, 'requirements-training'):
                    export_tensorboard(root, models=('M2',))
            self.assertFalse((root / 'logs/tensorboard').exists())

    def test_bad_steps_and_output_outside_repo_are_rejected(self):
        with temporary_workspace() as root:
            directory = export_fixture(root)
            history = directory / 'history.csv'
            history.write_text(history.read_text(encoding='utf-8').replace('1,0.1', '2,0.1'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unordered'):
                export_tensorboard(root, models=('M2',))
            with self.assertRaisesRegex(ValueError, 'inside'):
                export_tensorboard(root, models=('M2',), output_dir=root.parent)
