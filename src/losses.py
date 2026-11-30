"""Binary losses on valid pixels, with explicit epoch reduction rules."""

import math

import torch
from torch import nn
from torch.nn import functional as F


LOSS_LABELS = {'bce_dice': 'BCE + soft Dice', 'dice': 'Soft Dice',
               'focal': 'Binary Focal', 'tversky': 'Tversky'}


def _masked_inputs(logits, target, valid_mask):
    if logits.ndim != 4 or logits.shape[1] != 1 or logits.shape != target.shape:
        raise ValueError('Expected matching B1HW logits and targets')
    if valid_mask is None or valid_mask.shape != logits.shape:
        raise ValueError('A matching valid_mask is required to exclude padding')
    logits, target = logits.float(), target.to(device=logits.device, dtype=torch.float32)
    valid_mask = valid_mask.to(logits.device)
    if not torch.isfinite(logits).all() or not ((target == 0) | (target == 1)).all():
        raise ValueError('Nonfinite logits or nonbinary target')
    if not ((valid_mask == 0) | (valid_mask == 1)).all():
        raise ValueError('valid_mask must contain 0/1')
    valid = valid_mask.float()
    if not valid.flatten(1).any(1).all():
        raise ValueError('Every image needs valid pixels')
    return logits, target, valid


def _soft_dice(logits, target, valid, smooth):
    probability, truth = logits.sigmoid() * valid, target * valid
    dims = (1, 2, 3)
    return 1 - ((2 * (probability * truth).sum(dims) + smooth)
                / (probability.sum(dims) + truth.sum(dims) + smooth)).mean()


def _positive_smooth(smooth):
    if not math.isfinite(smooth) or smooth <= 0:
        raise ValueError('smooth must be finite and positive')


class MaskedLoss(nn.Module):
    def forward(self, logits, target, valid_mask):
        return self.components(logits, target, valid_mask)['loss']

    def epoch_loss(self, averages):
        return sum(averages.values())


class BCEDiceLoss(MaskedLoss):
    """BCE trung bình pixel hợp lệ; Dice trung bình từng ảnh, trọng số mặc định 1:1."""

    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1e-6):
        super().__init__()
        if not all(math.isfinite(v) and v >= 0 for v in (bce_weight, dice_weight)):
            raise ValueError("Loss weights must be finite and nonnegative")
        if bce_weight + dice_weight == 0 or not math.isfinite(smooth) or smooth <= 0:
            raise ValueError("At least one loss weight and smooth must be positive")
        self.bce_weight, self.dice_weight, self.smooth = bce_weight, dice_weight, smooth

    reductions = {'bce': 'pixels', 'soft_dice_loss': 'images'}

    def epoch_loss(self, averages):
        return self.bce_weight * averages['bce'] + self.dice_weight * averages['soft_dice_loss']

    def components(self, logits, target, valid_mask):
        logits, target, valid = _masked_inputs(logits, target, valid_mask)
        # Compute in float32 even with mixed precision, for stable reductions.
        bce = (F.binary_cross_entropy_with_logits(logits, target, reduction='none') * valid).sum() / valid.sum()
        dice = _soft_dice(logits, target, valid, self.smooth)
        return {'loss': self.bce_weight * bce + self.dice_weight * dice, 'bce': bce, 'soft_dice_loss': dice}


class DiceLoss(MaskedLoss):
    reductions = {'soft_dice_loss': 'images'}

    def __init__(self, smooth=1e-6):
        super().__init__()
        _positive_smooth(smooth)
        self.smooth = smooth

    def components(self, logits, target, valid_mask):
        logits, target, valid = _masked_inputs(logits, target, valid_mask)
        loss = _soft_dice(logits, target, valid, self.smooth)
        return {'loss': loss, 'soft_dice_loss': loss}


class BinaryFocalLoss(MaskedLoss):
    reductions = {'focal_loss': 'pixels'}

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError('Focal alpha must be in [0,1]')
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError('Focal gamma must be finite and nonnegative')
        self.alpha, self.gamma = alpha, gamma

    def components(self, logits, target, valid_mask):
        logits, target, valid = _masked_inputs(logits, target, valid_mask)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        # log(1-p_t) stays finite even for saturated sigmoid probabilities.
        log_one_minus_pt = F.logsigmoid(-logits * (2 * target - 1))
        modulation = (self.gamma * log_one_minus_pt).exp()
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = (alpha_t * modulation * bce * valid).sum() / valid.sum()
        return {'loss': loss, 'focal_loss': loss}


class TverskyLoss(MaskedLoss):
    reductions = {'tversky_loss': 'images'}

    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-6):
        super().__init__()
        _positive_smooth(smooth)
        if not all(math.isfinite(v) and v >= 0 for v in (alpha, beta)) or alpha + beta == 0:
            raise ValueError('Tversky alpha/beta must be nonnegative with a positive sum')
        self.alpha, self.beta, self.smooth = alpha, beta, smooth

    def components(self, logits, target, valid_mask):
        logits, target, valid = _masked_inputs(logits, target, valid_mask)
        p = logits.sigmoid()
        dims = (1, 2, 3)
        tp = (valid * p * target).sum(dims)
        fp = (valid * p * (1 - target)).sum(dims)
        fn = (valid * (1 - p) * target).sum(dims)
        loss = 1 - ((tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)).mean()
        return {'loss': loss, 'tversky_loss': loss}


def build_loss(settings):
    name = settings['loss']
    params = dict(settings.get('loss_params', {}))
    if name == 'bce_dice':
        return BCEDiceLoss(settings.get('bce_weight', 1.0), settings.get('dice_weight', 1.0), **params)
    classes = {'dice': DiceLoss, 'focal': BinaryFocalLoss, 'tversky': TverskyLoss}
    if name not in classes:
        raise ValueError(f'Unknown loss: {name}')
    return classes[name](**params)


def loss_definition(settings):
    """Resolved parameters recorded with each run, including default values."""
    criterion = build_loss(settings)
    names = ('bce_weight', 'dice_weight', 'smooth', 'alpha', 'beta', 'gamma')
    return {'name': settings['loss'],
            'parameters': {key: getattr(criterion, key) for key in names if hasattr(criterion, key)},
            'reductions': criterion.reductions, 'ignore_padding': True}
