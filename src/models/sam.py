"""Frozen original SAM ViT-B, explicit official checkpoint download/loading."""

import importlib.metadata
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

from ..datasets.common import file_sha256
from ..sam_prompts import select_candidate

SOURCE_REPO = 'https://github.com/facebookresearch/segment-anything'
SOURCE_REVISION = 'dca509fe793f601edb92606367a655c15ac00fdf'
CHECKPOINT_URL = 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth'
CHECKPOINT_SHA256 = 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'


def prepare_checkpoint(path, *, download=False):
    """Never replace an existing file; incomplete downloads use a .part file."""
    path = Path(path)
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f'{path}: provide the original checkpoint or explicitly enable download')
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + '.part')
        try:
            with urlopen(CHECKPOINT_URL, timeout=60) as source, partial.open('wb') as destination:
                while chunk := source.read(1024 * 1024):
                    destination.write(chunk)
            if file_sha256(partial) != CHECKPOINT_SHA256:
                raise ValueError('Downloaded SAM checkpoint SHA-256 mismatch')
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    digest = file_sha256(path)
    if digest != CHECKPOINT_SHA256:
        raise ValueError('SAM checkpoint SHA-256 mismatch; expected original Meta ViT-B weights')
    return path


def _package_info():
    import segment_anything
    directory = Path(segment_anything.__file__).parent
    source_hashes = {p.relative_to(directory).as_posix(): file_sha256(p) for p in sorted(directory.rglob('*.py'))}
    version, installed_commit = None, None
    try:
        distribution = importlib.metadata.distribution('segment-anything')
        version = distribution.version
        direct = json.loads(distribution.read_text('direct_url.json') or '{}')
        installed_commit = direct.get('vcs_info', {}).get('commit_id')
    except importlib.metadata.PackageNotFoundError:
        pass  # Unverifiable installations are rejected below.
    if installed_commit != SOURCE_REVISION:
        raise ValueError('SAM revision is missing or differs: install the pinned source from requirements-sam.txt')
    return {'package_version': version, 'installed_commit': installed_commit,
            'source_revision_verified': installed_commit == SOURCE_REVISION,
            'package_source_sha256': source_hashes}


class FrozenSAM:
    """Use SamPredictor for RGB preprocessing, prompt transforms and postprocess.

    No HF processor, CNN 256px letterbox, optimizer, labels in model forward,
    test-time augmentation or iterative prompt correction is used.
    """

    def __init__(self, checkpoint, device='cpu', *, download=False):
        try:
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as error:
            raise RuntimeError('Install SAM dependencies: python -m pip install -r requirements-sam.txt') from error
        package = _package_info()
        checkpoint = prepare_checkpoint(checkpoint, download=download)
        self.model = sam_model_registry['vit_b'](checkpoint=None)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).to(device=device, dtype=torch.float32).eval()
        self.predictor = SamPredictor(self.model)
        self.provenance = {'source_repo': SOURCE_REPO, 'expected_source_revision': SOURCE_REVISION,
            **package, 'checkpoint_url': CHECKPOINT_URL, 'checkpoint_sha256': file_sha256(checkpoint),
            'model_type': 'vit_b', 'frozen': True, 'parameters': sum(p.numel() for p in self.model.parameters()),
            'input': 'original_RGB_uint8_0_255', 'resize': 'official_ResizeLongestSide_1024',
            'padding': 'official_right_bottom_after_normalization',
            'postprocess': 'official_original_size_logits', 'mask_threshold': 0.0,
            'threshold_operator': '>', 'precision': 'float32'}

    @torch.inference_mode()
    def set_image(self, image):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
            raise ValueError('SAM expects original RGB HWC uint8')
        self.model.eval()
        with torch.autocast(device_type=self.model.device.type, enabled=False):
            self.predictor.set_image(image, image_format='RGB')
        self.original_shape = image.shape[:2]

    @torch.inference_mode()
    def predict(self, prompt, kind):
        if not hasattr(self, 'original_shape'):
            raise RuntimeError('Call set_image before requesting a SAM prediction')
        if kind == 'S1':
            inputs = {'point_coords': np.asarray([prompt['point']], dtype=np.float32),
                      'point_labels': np.asarray([1], dtype=np.int32)}
        elif kind == 'S2':
            inputs = {'box': np.asarray(prompt['box'], dtype=np.float32)}
        else:
            raise ValueError('Expected prompt S1 or S2')
        with torch.autocast(device_type=self.model.device.type, enabled=False):
            masks, qualities, _ = self.predictor.predict(**inputs, multimask_output=True, return_logits=True)
        logits, index, scores = select_candidate(masks, qualities, self.original_shape)
        return logits > 0.0, {'candidate_index': index, 'predicted_quality': scores[index],
                               'candidate_qualities': scores}
