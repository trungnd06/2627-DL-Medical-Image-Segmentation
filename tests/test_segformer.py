"""Offline M3 checks: synthetic encoder files and tensors, no pretrained download."""

import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from PIL import Image

from test_data_preparation import temporary_workspace
from src.datasets.common import file_sha256
from src.datasets.transforms import SegmentationTransform
from src.losses import BCEDiceLoss
from src.metrics import restore_original_logits
from src.model_analysis import load_checkpoint_model
from src.models.segformer import B0_CONFIG, SegFormer
from src.training import run_training
from src.utils import load_config


class SegFormerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_binary_shape_gradients_padding_and_original_geometry(self):
        with patch('src.models.segformer._encoder_files', side_effect=AssertionError('No network')):
            model = SegFormer(None)
        output = model(torch.randn(2, 3, 256, 256))
        self.assertEqual(tuple(output.shape), (2, 1, 256, 256))
        output.retain_grad()
        truth = torch.zeros_like(output)
        truth[:, :, 50:200, 40:180] = 1
        valid = torch.ones_like(output)
        valid[:, :, :20] = 0
        loss = BCEDiceLoss()(output, truth, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(output.grad[:, :, :20].abs().sum().item(), 0)
        for parameter in model.parameters():
            self.assertTrue(parameter.requires_grad)
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        model.eval()
        transform = SegmentationTransform(size=256)
        sample = transform.apply(Image.new('RGB', (93, 53)), Image.new('L', (93, 53)))
        with torch.no_grad():
            native = restore_original_logits(model(sample['image'][None]), [sample['geometry']])[0]
            odd = model(torch.randn(1, 3, 65, 97))
        self.assertEqual(tuple(native.shape), (1, 1, 53, 93))
        self.assertEqual(tuple(odd.shape), (1, 1, 65, 97))
        self.assertEqual(model.provenance['labels'], {'background': 0, 'polyp': 1})

    def test_verified_encoder_load_keeps_new_head_and_rejects_wrong_source(self):
        random = SegFormer(None, init_seed=42)
        state = {f'segformer.{key}': value.clone() for key, value in random.network.segformer.state_dict().items()}
        state[next(iter(state))] += 1
        state.update({'classifier.weight': torch.zeros(1000, 256), 'classifier.bias': torch.zeros(1000)})
        with temporary_workspace() as root:
            config, weights = root / 'config.json', root / 'pytorch_model.bin'
            config.write_text(json.dumps(B0_CONFIG), encoding='utf-8')
            torch.save(state, weights)
            digest = file_sha256(weights)
            with patch('src.models.segformer._encoder_files', return_value=(config, weights)):
                loaded = SegFormer('imagenet', encoder_sha256=digest)
                self.assertEqual(loaded.provenance['decoder_initial_sha256'], random.provenance['decoder_initial_sha256'])
                self.assertNotEqual(loaded.provenance['encoder_initial_sha256'], random.provenance['encoder_initial_sha256'])
                self.assertEqual(loaded.provenance['loaded_encoder_keys'], len(state) - 2)
                self.assertEqual(loaded.provenance['encoder_file_sha256'], digest)
                self.assertEqual(loaded.provenance['ignored_checkpoint_keys'], ['classifier.bias', 'classifier.weight'])
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    SegFormer('imagenet', encoder_sha256='0' * 64)
                config.write_text(json.dumps({**B0_CONFIG, 'hidden_sizes': [64, 128, 320, 512]}), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'not MiT-B0'):
                    SegFormer('imagenet', encoder_sha256=digest)
                config.write_text(json.dumps(B0_CONFIG), encoding='utf-8')
                state['decode_head.classifier.weight'] = torch.zeros(1, 256, 1, 1)
                torch.save(state, weights)
                with self.assertRaisesRegex(ValueError, 'segmentation-head weights'):
                    SegFormer('imagenet', encoder_sha256=file_sha256(weights))
        with self.assertRaisesRegex(ValueError, 'immutable'):
            SegFormer(None, encoder_revision='main')

    def test_m3_dispatch_checkpoint_roundtrip_without_training_or_downloading(self):
        config = copy.deepcopy(load_config(Path(__file__).resolve().parents[1] / 'configs/segformer.yaml'))
        config['data']['image_size'] = [64, 64]
        config['model']['encoder_weights'] = None
        config['loader']['batch_size'] = 2
        scores = dict(loss=1., bce=.5, soft_dice_loss=.5, dice=.5, iou=1/3,
                      precision=.5, recall=.5, samples=2)
        rows = [{'image_id': f'Kvasir-SEG/{i}.jpg', 'dice': .5, 'iou': 1/3} for i in (2, 3)]
        with temporary_workspace() as root:
            (root / 'README.md').touch()
            (root / 'src/datasets').mkdir(parents=True)
            (root / 'splits').mkdir()
            checksums = {}
            for i in range(4):
                for kind in ('images', 'masks'):
                    path = root / 'data/Kvasir-SEG' / kind / f'{i}.jpg'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new('RGB' if kind == 'images' else 'L', (73, 45), 'white').save(path)
                    checksums[f'{kind}/{i}.jpg'] = file_sha256(path)
            (root / 'data/dataset_manifest.json').write_text(json.dumps({
                'datasets': {'Kvasir-SEG': {'files_sha256': checksums}}}), encoding='utf-8')
            for name, content in (('kvasir_train.txt', '0\n1\n'), ('kvasir_val.txt', '2\n3\n'),
                                  ('kvasir_test.txt', '4\n'), ('clinicdb_external.txt', '5\n')):
                (root / 'splits' / name).write_text(content, encoding='utf-8')
            before = {p.name: p.read_bytes() for p in (root / 'splits').iterdir()}
            (root / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
            with patch('src.models.segformer._encoder_files', side_effect=AssertionError('No download')), \
                 patch('src.training._review_status', return_value={'ready_for_final_reporting': True}), \
                 patch('src.training.run_epoch', return_value=(scores, rows)) as epoch:
                result = run_training(root, 'config.yaml', mode='smoke', samples=2, device='cpu', progress=False)
            self.assertEqual(epoch.call_count, 2)  # mocked epochs; no optimizer step
            self.assertEqual(result['metadata']['experiment_id'], 'M3')
            self.assertEqual(result['run_dir'].parent.name, 'M3')
            self.assertEqual(result['metadata']['parameters'], 3714401)
            for name in ('best.pt', 'last.pt', 'history.csv', 'best_val_metrics.csv', 'metadata.json',
                         'config.yaml', 'learning_curves.png', 'predictions_best.png', 'architecture.png', 'architecture.txt'):
                self.assertTrue((result['run_dir'] / name).is_file(), name)
            # Pretend the initialization config requests ImageNet: restoring the saved
            # state must still construct an offline model, never fetch these weights.
            checkpoint = torch.load(result['run_dir'] / 'best.pt', weights_only=True)
            checkpoint['config']['model']['encoder_weights'] = 'imagenet'
            torch.save(checkpoint, result['run_dir'] / 'best.pt')
            with patch('src.models.segformer._encoder_files', side_effect=AssertionError('No download on restore')):
                restored = load_checkpoint_model(result['run_dir'])
            for key, value in restored.state_dict().items():
                torch.testing.assert_close(value, checkpoint['model_state_dict'][key])
            self.assertEqual(before, {p.name: p.read_bytes() for p in (root / 'splits').iterdir()})


if __name__ == '__main__':
    unittest.main()
