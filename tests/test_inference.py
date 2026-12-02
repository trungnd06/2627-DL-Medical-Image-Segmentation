import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from PIL import Image

from src.inference import predict_image
from test_data_preparation import temporary_workspace


class RedChannelModel(torch.nn.Module):
    def forward(self, image):
        return image[:, :1]


class ImageOnlyInferenceTests(unittest.TestCase):
    def test_invalid_image_fails_before_loading_model(self):
        with temporary_workspace() as root:
            (root / 'best.pt').write_bytes(b'checkpoint')
            (root / 'broken.png').write_bytes(b'not an image')
            with patch('src.inference.torch.load', side_effect=AssertionError('Must not load')):
                with self.assertRaises(OSError):
                    predict_image(root, 'broken.png', 'best.pt')
            self.assertFalse((root / 'results').exists())

    def test_nonfinite_prediction_is_rejected_without_saving_mask(self):
        for value in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(value=value), temporary_workspace() as root:
                Image.new('RGB', (7, 3)).save(root / 'input.png')
                config = yaml.safe_load(Path('configs/unet.yaml').read_text(encoding='utf-8'))
                config['data']['image_size'] = [32, 32]
                torch.save({'config': config, 'model_state_dict': {}, 'mode': 'full', 'epoch': 10}, root / 'best.pt')
                model = RedChannelModel()
                with patch.object(model, 'forward', return_value=torch.full((1, 1, 32, 32), value)), \
                     patch('src.inference.build_model', return_value=model):
                    with self.assertRaisesRegex(ValueError, 'non-finite logits'):
                        predict_image(root, 'input.png', 'best.pt', device='cpu')
                self.assertFalse((root / 'results').exists())

    def test_image_only_prediction_unpads_to_original_dimensions_offline(self):
        with temporary_workspace() as root:
            Image.new('RGB', (73, 29), (255, 20, 20)).save(root / 'input.png')
            config = yaml.safe_load(Path('configs/unet.yaml').read_text(encoding='utf-8'))
            config['data']['image_size'] = [32, 32]
            torch.save({'config': config, 'model_state_dict': {}, 'mode': 'full', 'epoch': 10}, root / 'best.pt')
            with patch('src.inference.build_model', return_value=RedChannelModel()) as construct:
                output = predict_image(root, 'input.png', 'best.pt', device='cpu')
            self.assertFalse(construct.call_args.kwargs['pretrained'])
            with Image.open(output / 'mask.png') as mask:
                self.assertEqual(mask.size, (73, 29))
                self.assertTrue((np.asarray(mask) == 255).all())
            with Image.open(output / 'overlay.png') as overlay:
                self.assertEqual(overlay.size, (73, 29))
            metadata = json.loads((output / 'metadata.json').read_text())
            self.assertFalse(metadata['uses_ground_truth'])
            self.assertEqual(metadata['epoch'], 10)
            self.assertFalse((root / 'data').exists())

    def test_hash_mismatch_and_output_outside_results_fail_before_model_load(self):
        with temporary_workspace() as root:
            (root / 'best.pt').write_bytes(b'not a trusted checkpoint')
            with patch('src.inference.torch.load', side_effect=AssertionError('Must not load')):
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    predict_image(root, 'image.png', 'best.pt', checkpoint_sha256='0'*64)
                with self.assertRaisesRegex(ValueError, 'results'):
                    predict_image(root, 'image.png', 'best.pt', output_dir='checkpoints')
            self.assertFalse((root / 'results').exists())
