"""Oracle prompts, frozen inference and saved results; no weight downloads."""

import copy
import importlib.util
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

if importlib.util.find_spec('scipy') is None:
    raise unittest.SkipTest('Optional SAM prompt tests require requirements-sam.txt (SciPy)')

from test_data_preparation import temporary_workspace
from src.datasets.common import SPLIT_DEFINITIONS, file_sha256
from src.models.sam import SOURCE_REVISION, FrozenSAM, _package_info, prepare_checkpoint
from src.sam_evaluation import evaluation_inputs, protocol, run_sam_evaluation
from src.sam_prompts import oracle_prompts, select_candidate
from src.sam_reporting import find_sam_run, load_sam_run, plot_sam_metrics, plot_sam_predictions, report_sam
from src.utils import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def source_fixture(root):
    config = load_config(PROJECT_ROOT / 'configs/sam.yaml')
    (root / 'configs').mkdir()
    (root / 'configs/sam.yaml').write_bytes((PROJECT_ROOT / 'configs/sam.yaml').read_bytes())
    (root / 'splits').mkdir()
    for _, _, name in SPLIT_DEFINITIONS.values():
        (root / 'splits' / name).write_text('a\nb\n' if name == 'kvasir_val.txt' else 'unused\n', encoding='utf-8')
    files = {}
    for stem in ('a', 'b'):
        mask = np.zeros((9, 17), dtype=np.uint8)
        if stem == 'a':
            mask[2:7, 4:13] = 255
        for kind in ('images', 'masks'):
            path = root / 'data/Kvasir-SEG' / kind / f'{stem}.jpg'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.repeat(mask[..., None], 3, 2) if kind == 'images' else mask).save(path, quality=100)
            files[f'{kind}/{stem}.jpg'] = file_sha256(path)
    (root / 'data/dataset_manifest.json').write_text(json.dumps({'datasets': {'Kvasir-SEG': {'files_sha256': files}}}), encoding='utf-8')
    return config


class FakeSAM:
    """Oracle GT is never supplied; S1 deliberately predicts only one pixel."""
    embeddings = 0

    def __init__(self, *args, **kwargs):
        self.provenance = {'frozen': True, 'fixture': True}

    def set_image(self, image):
        type(self).embeddings += 1
        self.shape = image.shape[:2]

    def predict(self, prompt, kind):
        mask = np.zeros(self.shape, dtype=bool)
        if kind == 'S1':
            x, y = prompt['point']
            mask[y, x] = True
        else:
            x1, y1, x2, y2 = prompt['box']
            mask[y1:y2 + 1, x1:x2 + 1] = True
        return mask, {'candidate_index': 1, 'predicted_quality': 0.9, 'candidate_qualities': [0.2, 0.9, 0.4]}


class SAMTests(unittest.TestCase):
    def test_prompts_handle_ties_borders_components_and_pixel_centers(self):
        # All foreground: explicit outside background and row/column tie break.
        self.assertEqual(oracle_prompts(np.ones((4, 6))), {'point': [1, 1], 'box': [0, 0, 5, 3]})
        mask = np.zeros((9, 17), dtype=bool)
        mask[2:7, 4:13] = True
        self.assertEqual(oracle_prompts(mask), {'point': [6, 4], 'box': [4, 2, 12, 6]})
        mask[0, 16] = True
        self.assertEqual(oracle_prompts(mask)['box'], [4, 0, 16, 6])
        single = np.zeros((3, 8), dtype=bool)
        single[0, 7] = True
        self.assertEqual(oracle_prompts(single), {'point': [7, 0], 'box': [7, 0, 7, 0]})
        self.assertIsNone(oracle_prompts(np.zeros((4, 7))))
        for bad in (np.ones((2, 3, 1)), np.array([[0, 255]]), np.empty((0, 2)), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                oracle_prompts(bad)

    def test_candidate_selection_uses_predicted_quality_even_when_mask_is_worse(self):
        candidates = np.zeros((3, 4, 7), dtype=np.float32)
        candidates[0] = 1  # Could match GT perfectly, but it has lower predicted quality.
        chosen, index, qualities = select_candidate(candidates, [0.1, 1.2, 1.2], (4, 7))
        self.assertEqual(index, 1)
        self.assertFalse(chosen.any())
        self.assertEqual(qualities, [0.1, 1.2, 1.2])
        for masks, scores in ((candidates[:, :2], [0, 1, 2]), (candidates, [0, np.nan, 1]), (candidates, [1])):
            with self.assertRaises(ValueError):
                select_candidate(masks, scores, (4, 7))

    def test_checkpoint_download_is_explicit_and_checksum_checked_without_overwrite(self):
        with temporary_workspace() as root:
            destination = root / 'sam.pth'
            with patch('src.models.sam.urlopen', side_effect=AssertionError('No implicit network')):
                with self.assertRaises(FileNotFoundError):
                    prepare_checkpoint(destination)
            with patch('src.models.sam.urlopen', return_value=io.BytesIO(b'wrong weights')):
                with self.assertRaises(ValueError):
                    prepare_checkpoint(destination, download=True)
            self.assertFalse(destination.exists())
            self.assertFalse(destination.with_suffix('.pth.part').exists())
            destination.write_bytes(b'keep existing file')
            with patch('src.models.sam.urlopen', side_effect=AssertionError('No replacement download')):
                with self.assertRaises(ValueError):
                    prepare_checkpoint(destination, download=True)
            self.assertEqual(destination.read_bytes(), b'keep existing file')

    def test_protocol_and_final_split_guards_precede_model_or_result_creation(self):
        config = load_config(PROJECT_ROOT / 'configs/sam.yaml')
        for section, key, value in (('prompts', 'point', 'random'), ('model', 'type', 'vit_h'),
                                    ('evaluation', 'multimask_output', False)):
            altered = copy.deepcopy(config)
            altered[section][key] = value
            with self.assertRaises(ValueError):
                protocol(altered)
        with temporary_workspace() as root:
            source_fixture(root)
            with patch('src.sam_evaluation.FrozenSAM', side_effect=AssertionError('No model')):
                for split in ('test', 'external', 'train'):
                    with self.assertRaises(ValueError):
                        run_sam_evaluation(root, splits=[split])
            self.assertFalse((root / 'results').exists())

    def test_paired_evaluation_empty_denominator_native_masks_and_offline_reporting(self):
        with temporary_workspace() as root:
            config = source_fixture(root)
            before = {p.name: p.read_bytes() for p in (root / 'splits').glob('*')}
            FakeSAM.embeddings = 0
            with patch('src.sam_evaluation.current_review_status', return_value={'ready_for_final_reporting': True}), \
                 patch('src.sam_evaluation.FrozenSAM', FakeSAM):
                directory = run_sam_evaluation(root, device='cpu', progress=False)
                result = load_sam_run(root, directory)
                self.assertEqual(FakeSAM.embeddings, 1)
                self.assertEqual(len(result['rows']), 4)
                for row in result['summary']:
                    self.assertEqual((row['total'], row['evaluated'], row['empty_gt_skipped']), (2, 1, 1))
                self.assertEqual(result['summary'][1]['dice'], 1.0)
                for row in result['rows']:
                    if row['status'] == 'evaluated':
                        with Image.open(directory / row['mask_path']) as mask:
                            self.assertEqual(mask.size, (17, 9))
                            self.assertLessEqual(set(np.unique(mask)), {0, 255})
                # A regenerated manifest may change timestamps/format, not source content.
                manifest_path = root / 'data/dataset_manifest.json'
                manifest = json.loads(manifest_path.read_text())
                manifest['verified_at'] = 'later'
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
                self.assertEqual(load_sam_run(root, directory)['directory'], directory)
                with patch('src.sam_evaluation.FrozenSAM', side_effect=AssertionError('Reporting must not load SAM')):
                    report = report_sam(root, run_dir=directory)
                    self.assertIn('oracle prompt', report['markdown'])
                    self.assertEqual(report['example_ids'], ['Kvasir-SEG/a.jpg'])
                    self.assertTrue(plot_sam_metrics(report).is_file())
                    self.assertTrue(plot_sam_predictions(report).is_file())
                diagnostic = run_sam_evaluation(root, device='cpu', limit=1, progress=False)
                self.assertEqual(find_sam_run(root)['directory'], directory)
                with self.assertRaises(ValueError):
                    load_sam_run(root, diagnostic)
                (directory / 'per_image_metrics.csv').write_text('changed', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'artifact changed'):
                    load_sam_run(root, directory)
            self.assertEqual(before, {p.name: p.read_bytes() for p in (root / 'splits').glob('*')})

    def test_all_empty_gt_has_no_invented_metrics_or_examples(self):
        with temporary_workspace() as root:
            source_fixture(root)
            (root / 'splits/kvasir_val.txt').write_text('b\n', encoding='utf-8')
            with patch('src.sam_evaluation.current_review_status', return_value={'ready_for_final_reporting': True}), \
                 patch('src.sam_evaluation.FrozenSAM', FakeSAM):
                directory = run_sam_evaluation(root, device='cpu', progress=False)
                result = report_sam(root, run_dir=directory)
                self.assertEqual(result['summary'][0]['evaluated'], 0)
                self.assertIsNone(result['summary'][0]['dice'])
                self.assertEqual(result['example_ids'], [])
                self.assertIn('N/A', result['markdown'])
                self.assertTrue(plot_sam_metrics(result).is_file())
                self.assertIsNone(plot_sam_predictions(result))

    def test_changed_source_and_failed_run_are_detected(self):
        with temporary_workspace() as root:
            config = source_fixture(root)
            with patch('src.sam_evaluation.current_review_status', return_value={'ready_for_final_reporting': True}), \
                 patch('src.sam_evaluation.FrozenSAM', FakeSAM), \
                 patch.object(FakeSAM, 'predict', side_effect=RuntimeError('decoder failed')):
                with self.assertRaisesRegex(RuntimeError, 'decoder failed'):
                    run_sam_evaluation(root, device='cpu', progress=False)
                self.assertIsNone(find_sam_run(root))
                metadata = next((root / 'results/SAM').glob('*/metadata.json'))
                self.assertEqual(json.loads(metadata.read_text())['status'], 'failed')
                (root / 'data/Kvasir-SEG/images/a.jpg').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'modified source'):
                    evaluation_inputs(root, config)


@unittest.skipUnless(importlib.util.find_spec('segment_anything'), 'Optional official SDK: install requirements-sam.txt')
class OfficialSAMIntegrationTests(unittest.TestCase):
    def test_sdk_revision_must_match_the_pinned_commit(self):
        with patch('src.models.sam.importlib.metadata.distribution') as distribution:
            distribution.return_value.version = '1.0'
            for commit in (None, 'different'):
                distribution.return_value.read_text.return_value = json.dumps({'vcs_info': {'commit_id': commit}})
                with self.assertRaisesRegex(ValueError, 'revision'):
                    _package_info()
            distribution.return_value.read_text.return_value = json.dumps({'vcs_info': {'commit_id': SOURCE_REVISION}})
            self.assertTrue(_package_info()['source_revision_verified'])

    def test_official_predictor_frozen_wrapper_and_original_geometry_with_tiny_random_model(self):
        from segment_anything import sam_model_registry
        from segment_anything.modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer

        def tiny_model(checkpoint=None):
            return Sam(image_encoder=ImageEncoderViT(depth=1, embed_dim=32, img_size=32, mlp_ratio=2,
                       norm_layer=torch.nn.LayerNorm, num_heads=4, patch_size=16, out_chans=32),
                prompt_encoder=PromptEncoder(embed_dim=32, image_embedding_size=(2, 2), input_image_size=(32, 32), mask_in_chans=16),
                mask_decoder=MaskDecoder(num_multimask_outputs=3, transformer=TwoWayTransformer(depth=1, embedding_dim=32,
                    mlp_dim=64, num_heads=4), transformer_dim=32, iou_head_depth=3, iou_head_hidden_dim=32))

        with temporary_workspace() as root:
            weights = root / 'tiny_random.pth'
            torch.save(tiny_model().state_dict(), weights)
            with patch.dict(sam_model_registry, {'vit_b': tiny_model}), \
                 patch('src.models.sam.CHECKPOINT_SHA256', file_sha256(weights)), \
                 patch('src.models.sam.importlib.metadata.distribution') as distribution:
                distribution.return_value.version = '1.0'
                distribution.return_value.read_text.return_value = json.dumps({'vcs_info': {'commit_id': SOURCE_REVISION}})
                model = FrozenSAM(weights, 'cpu')
                with self.assertRaisesRegex(RuntimeError, 'set_image'):
                    model.predict({}, 'S1')
                self.assertFalse(model.model.training)
                self.assertTrue(all(not p.requires_grad for p in model.model.parameters()))
                model.set_image(np.zeros((9, 21, 3), dtype=np.uint8))
                self.assertEqual(model.predictor.original_size, (9, 21))
                self.assertEqual(model.predictor.input_size, (14, 32))
                point = np.array([[20., 8.]])
                transformed = model.predictor.transform.apply_coords(point, (9, 21))
                np.testing.assert_allclose(transformed, [[20 * 32 / 21, 8 * 14 / 9]])
                for kind in ('S1', 'S2'):
                    mask, candidate = model.predict({'point': [10, 4], 'box': [0, 0, 20, 8]}, kind)
                    self.assertEqual(mask.shape, (9, 21))
                    self.assertEqual(mask.dtype, np.bool_)
                    self.assertEqual(len(candidate['candidate_qualities']), 3)
                    self.assertEqual(candidate['candidate_index'], int(np.argmax(candidate['candidate_qualities'])))
                self.assertIsNone(model.model.image_encoder.patch_embed.proj.weight.grad)


if __name__ == '__main__':
    unittest.main()
