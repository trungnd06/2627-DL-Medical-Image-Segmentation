"""Explicit image-only prediction from a completed trained checkpoint."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

from .datasets.common import file_sha256
from .datasets.transforms import SegmentationTransform
from .metrics import restore_original_logits
from .models import build_model, experiment_id
from .training import select_device


def predict_image(project_root, image_path, checkpoint_path, *, output_dir='results/predictions',
                  device='auto', checkpoint_sha256=None):
    """Restore trained weights offline; return original-size mask/overlay without a target."""
    root = Path(project_root).resolve()
    image_path = (root / image_path).resolve()
    checkpoint_path = (root / checkpoint_path).resolve()
    output = (root / output_dir).resolve()
    if not output.is_relative_to(root / 'results'):
        raise ValueError('Prediction output must stay inside results/')
    checksum = file_sha256(checkpoint_path)
    if checkpoint_sha256 is not None and checksum != checkpoint_sha256:
        raise ValueError('Checkpoint SHA-256 does not match')
    with Image.open(image_path) as source:
        original = source.convert('RGB')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['mode'] != 'full':
        raise ValueError('Demo requires a full training checkpoint')
    config = checkpoint['config']
    data = config['data']
    selected_device = select_device(device)
    model = build_model(config['model'], config['seed'], pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.requires_grad_(False).to(device=selected_device, dtype=torch.float32).eval()
    transform = SegmentationTransform(size=tuple(data['image_size']), training=False,
        mask_threshold=data['mask_threshold'], mean=data['mean'], std=data['std'],
        resize_mode=data['resize_mode'], image_pad_value=data['image_pad_value'])
    # The paired transform needs a placeholder; no annotation is read or used by the model.
    sample = transform.apply(original, Image.new('L', original.size, 0))
    with torch.inference_mode():
        logits = model(sample['image'].unsqueeze(0).to(selected_device))
        restored = restore_original_logits(logits, [sample['geometry']])[0]
        if not torch.isfinite(restored).all():
            raise ValueError('Prediction contains non-finite logits; no mask was saved')
        mask = (restored.sigmoid() >= config['evaluation']['threshold'])[0, 0].cpu().numpy()
    pixels = np.asarray(original).copy()
    pixels[mask] = (.55 * pixels[mask] + .45 * np.array([0, 255, 0])).astype(np.uint8)
    directory = output / (image_path.stem + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:6])
    directory.mkdir(parents=True, exist_ok=False)
    Image.fromarray(mask.astype(np.uint8) * 255).save(directory / 'mask.png')
    Image.fromarray(pixels).save(directory / 'overlay.png')
    metadata = {'experiment': experiment_id(config['model'], config['training']['loss']),
        'seed': config['seed'], 'epoch': checkpoint['epoch'], 'checkpoint_sha256': checksum,
        'image_sha256': file_sha256(image_path), 'original_size_wh': list(original.size),
        'threshold': config['evaluation']['threshold'], 'device': str(selected_device),
        'precision': 'float32', 'geometry': sample['geometry'], 'uses_ground_truth': False}
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n',encoding='utf-8')
    return directory
