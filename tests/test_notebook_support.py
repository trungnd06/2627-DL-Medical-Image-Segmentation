"""Presentation helpers must read saved runs without starting training/downloads."""

import unittest
from unittest.mock import patch

from PIL import Image

from test_comparison import saved_run
from test_data_preparation import temporary_workspace
from src.comparison import select_completed_runs
from src.datasets.duplicates import select_review_pairs
from src.datasets.statistics import sample_canvas
from src.models import build_model, experiment_id
from src.notebook_support import show_run_results, show_tensorboard_exports


class NotebookSupportTests(unittest.TestCase):
    def test_notebook_tensorboard_export_uses_validation_reference(self):
        with temporary_workspace() as root:
            reference = saved_run(root, 'M2', '20260101_reference')
            repeated = saved_run(root, 'M2', '20260102_seed44')
            import json
            import yaml
            for filename in ('metadata.json', 'config.yaml'):
                path = repeated / filename
                value = json.loads(path.read_text()) if filename.endswith('json') else yaml.safe_load(path.read_text())
                value['seed'] = 44
                path.write_text(json.dumps(value) if filename.endswith('json') else yaml.safe_dump(value))
            with patch('src.experiment_logging.export_tensorboard', return_value=[]) as export:
                show_tensorboard_exports(root, models=('M2',))
            self.assertEqual(export.call_args.kwargs['runs'], [('M2', reference)])

    def test_saved_result_display_closes_files_and_preserves_run_selection(self):
        with temporary_workspace() as root:
            run = saved_run(root, 'M2', '20260101_selected')
            saved_run(root, 'M2', '20260102_newer')
            for name in ('learning_curves.png', 'predictions_before.png', 'predictions_best.png'):
                Image.new('RGB', (20, 10)).save(run / name)
            with patch('IPython.display.display') as display, \
                 patch('src.visualization.plot_run_history', return_value=run / 'learning_curves.png'), \
                 patch('src.training.run_training', side_effect=AssertionError('No training')), \
                 patch('src.models.build_model', side_effect=AssertionError('No model construction')):
                selected = show_run_results(root, 'M2', run_dir=run, include_before=True)
            self.assertEqual(selected, run)
            images = [call.args[0] for call in display.call_args_list if isinstance(call.args[0], Image.Image)]
            self.assertEqual(len(images), 3)
            for image in images:
                self.assertIsNone(getattr(image, 'fp', None))
            choices = select_completed_runs(root, ('M1', 'M2'), run_dirs={'M2': run})
            self.assertIsNone(choices['M1'])
            self.assertEqual(choices['M2'], run)

    def test_missing_run_is_reported_without_attempting_to_plot(self):
        with temporary_workspace() as root:
            saved_run(root, 'M3', 'other_split', mismatched=True)
            with patch('src.visualization.plot_run_history', side_effect=AssertionError('No plot')):
                self.assertIsNone(show_run_results(root, 'M3'))

    def test_review_selection_supports_page_and_case_insensitive_id(self):
        rows = [{'pair_id': f'p-{i}', 'scope': 'Kvasir-SEG'} for i in range(8)]
        rows.append({'pair_id': 'external', 'scope': 'cross_dataset'})
        self.assertEqual(select_review_pairs(rows, page=2, per_page=6), rows[6:8])
        self.assertEqual(select_review_pairs(rows, pair_id=' P-2 '), [rows[2]])
        self.assertEqual(select_review_pairs(rows, scope='none'), [])
        for kwargs in ({'pair_id': 'unknown'}, {'page': 3}, {'per_page': 0}):
            with self.assertRaises(ValueError):
                select_review_pairs(rows, **kwargs)

    def test_dataset_gallery_and_model_identity_helpers(self):
        with temporary_workspace() as root:
            for kind, mode in (('images', 'RGB'), ('masks', 'L')):
                folder = root / 'Kvasir-SEG' / kind
                folder.mkdir(parents=True)
                Image.new(mode, (20, 10), 'white').save(folder / 'a.jpg')
            self.assertEqual(sample_canvas(root, 'Kvasir-SEG', 'a.jpg').size, (960, 280))
        for config, expected in (({'name': 'unet'}, 'M1'), ({'name': 'segformer'}, 'M3'),
                                 ({'name': 'pretrained_unet', 'encoder_weights': 'imagenet'}, 'M2'),
                                 ({'name': 'pretrained_unet', 'encoder_weights': None}, 'A1')):
            self.assertEqual(experiment_id(config), expected)
        for config in ({'name': 'unknown'}, {'name': 'unet', 'output_channels': 2},
                       {'name': 'pretrained_unet', 'encoder_weights': 'unsupported'}):
            with self.assertRaises(ValueError):
                build_model(config)


if __name__ == '__main__':
    unittest.main()
