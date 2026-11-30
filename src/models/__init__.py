"""Shared model construction for training and offline checkpoint restoration."""


EXPERIMENTS = ('M1', 'M2', 'M3', 'A1', 'L1', 'L2', 'L3')
LOSS_EXPERIMENTS = {'dice': 'L1', 'focal': 'L2', 'tversky': 'L3'}


def experiment_id(model_config, loss='bce_dice'):
    name = model_config['name']
    if loss != 'bce_dice':
        if name == 'pretrained_unet' and model_config.get('encoder_weights') == 'imagenet':
            return LOSS_EXPERIMENTS.get(loss)
        return None
    if name == 'pretrained_unet':
        return {'imagenet': 'M2', None: 'A1'}.get(model_config.get('encoder_weights'))
    return {'unet': 'M1', 'segformer': 'M3'}.get(name)


def build_model(model_config, seed=42, *, pretrained=True):
    """Construct explicitly; pretrained=False never requests initialization files."""
    name = model_config['name']
    if model_config.get('output_channels', 1) != 1 or experiment_id(model_config) is None:
        raise ValueError('Expected a binary unet, pretrained_unet or segformer')
    if name == 'unet':
        from .unet import UNet
        return UNet(channels=model_config['channels'], output_channels=1)
    weights = model_config.get('encoder_weights') if pretrained else None
    if name == 'pretrained_unet':
        from .pretrained_unet import PretrainedUNet
        return PretrainedUNet(encoder_weights=weights,
                              decoder_channels=model_config['decoder_channels'], init_seed=seed)
    from .segformer import SegFormer
    options = {key: value for key, value in model_config.items()
               if key not in ('name', 'output_channels', 'encoder_weights')}
    return SegFormer(encoder_weights=weights, **options, init_seed=seed)
