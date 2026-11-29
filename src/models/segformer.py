"""M3: MiT-B0 ImageNet encoder with a new binary SegFormer decode head."""

import copy
import json
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..datasets.common import file_sha256
from .pretrained_unet import state_digest

ENCODER_REPO = 'nvidia/mit-b0'
ENCODER_REVISION = '80983a413c30d36a39c20203974ae7807835e2b4'
ENCODER_SHA256 = '4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc'
B0_CONFIG = {
    'num_channels': 3, 'num_encoder_blocks': 4, 'depths': [2, 2, 2, 2],
    'sr_ratios': [8, 4, 2, 1], 'hidden_sizes': [32, 64, 160, 256],
    'patch_sizes': [7, 3, 3, 3], 'strides': [4, 2, 2, 2],
    'num_attention_heads': [1, 2, 5, 8], 'mlp_ratios': [4, 4, 4, 4],
    'hidden_act': 'gelu', 'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0, 'classifier_dropout_prob': 0.1,
    'drop_path_rate': 0.1, 'layer_norm_eps': 1e-6,
}


def _encoder_files(repo, revision, local_files_only):
    from huggingface_hub import hf_hub_download
    options = dict(repo_id=repo, revision=revision, local_files_only=local_files_only)
    config = hf_hub_download(filename='config.json', **options)
    weights = hf_hub_download(filename='pytorch_model.bin', **options)
    return Path(config), Path(weights)


class SegFormer(nn.Module):
    """Return full-input-resolution B1HW logits for the common masked BCE+Dice.

    Import is offline. Only an explicit construction with encoder_weights='imagenet'
    can download the pinned encoder files. No HF image processor or built-in loss
    is used; dataset transforms, labels and original-size evaluation remain shared.
    """

    def __init__(self, encoder_weights='imagenet', encoder_name=ENCODER_REPO,
                 encoder_revision=ENCODER_REVISION, encoder_sha256=ENCODER_SHA256,
                 decoder_hidden_size=256, init_seed=42, local_files_only=False):
        super().__init__()
        if encoder_weights not in ('imagenet', None):
            raise ValueError('encoder_weights must be imagenet or None')
        if encoder_name != ENCODER_REPO:
            raise ValueError('M3 uses the ImageNet-only nvidia/mit-b0 encoder')
        if not re.fullmatch(r'[0-9a-f]{40}', encoder_revision):
            raise ValueError('Use a full immutable encoder revision, not main')
        if not re.fullmatch(r'[0-9a-f]{64}', encoder_sha256):
            raise ValueError('Provide the encoder file SHA-256')
        if not isinstance(decoder_hidden_size, int) or decoder_hidden_size <= 0:
            raise ValueError('decoder_hidden_size must be positive')
        try:
            import transformers
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
        except ImportError as error:
            raise RuntimeError('Install M3 dependencies: python -m pip install -r requirements-training.txt') from error

        config = SegformerConfig(**copy.deepcopy(B0_CONFIG), num_labels=1,
                                 decoder_hidden_size=decoder_hidden_size,
                                 id2label={0: 'polyp'}, label2id={'polyp': 0})
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed)
            self.network = SegformerForSemanticSegmentation(config)
        self.provenance = {
            'library': 'transformers', 'version': transformers.__version__,
            'encoder': encoder_name, 'encoder_weights': encoder_weights,
            'encoder_revision': encoder_revision if encoder_weights else None,
            'encoder_weights_url': (f'https://huggingface.co/{encoder_name}/resolve/{encoder_revision}/pytorch_model.bin'
                                    if encoder_weights else None),
            'encoder_file_sha256': None, 'encoder_config_sha256': None,
            'decoder_hidden_size': decoder_hidden_size, 'decoder_initialization': 'new_random',
            'decoder_initial_sha256': state_digest(self.network.decode_head.state_dict()),
            'init_seed': init_seed, 'loaded_encoder_keys': 0, 'ignored_checkpoint_keys': [],
            'loaded_encoder_key_names': [],
            'preprocessing': 'shared_dataset_no_hf_image_processor',
            'labels': {'background': 0, 'polyp': 1}, 'output': 'one_channel_logits',
            'output_interpolation': 'bilinear_align_corners_false',
        }
        if encoder_weights is not None:
            config_path, weights_path = _encoder_files(encoder_name, encoder_revision, local_files_only)
            actual_digest = file_sha256(weights_path)
            if actual_digest != encoder_sha256:
                raise ValueError('Encoder file SHA-256 mismatch; do not load unexpected weights')
            source_config = json.loads(config_path.read_text(encoding='utf-8'))
            for key in ('depths', 'hidden_sizes', 'sr_ratios', 'patch_sizes', 'strides', 'num_attention_heads', 'mlp_ratios'):
                if source_config.get(key) != B0_CONFIG[key]:
                    raise ValueError(f'Encoder configuration is not MiT-B0: {key}')
            source = torch.load(weights_path, map_location='cpu', weights_only=True)
            if not isinstance(source, dict) or any(not isinstance(v, torch.Tensor) for v in source.values()):
                raise ValueError('Expected an ImageNet classification state dictionary')
            encoder_state = {k[len('segformer.'):]: v for k, v in source.items() if k.startswith('segformer.')}
            ignored = sorted(set(source) - {f'segformer.{key}' for key in encoder_state})
            if not encoder_state or set(ignored) - {'classifier.weight', 'classifier.bias'}:
                raise ValueError('Unexpected encoder checkpoint; segmentation-head weights are not accepted')
            self.network.segformer.load_state_dict(encoder_state, strict=True)
            self.provenance.update(encoder_file_sha256=actual_digest,
                encoder_config_sha256=file_sha256(config_path), loaded_encoder_keys=len(encoder_state),
                loaded_encoder_key_names=sorted(encoder_state), ignored_checkpoint_keys=ignored)
            if state_digest(self.network.decode_head.state_dict()) != self.provenance['decoder_initial_sha256']:
                raise RuntimeError('Loading encoder unexpectedly changed the new decode head')
        self.provenance['encoder_initial_sha256'] = state_digest(self.network.segformer.state_dict())
        for parameter in self.parameters():
            parameter.requires_grad_(True)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError('Expected B3HW inputs with H/W at least 32')
        logits = self.network(pixel_values=image, return_dict=True).logits
        return F.interpolate(logits, size=image.shape[-2:], mode='bilinear', align_corners=False)
