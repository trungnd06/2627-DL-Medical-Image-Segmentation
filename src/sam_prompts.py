"""Deterministic oracle prompts in the original mask coordinate system."""

import numpy as np
from scipy.ndimage import distance_transform_edt

POINT_RULE = 'edt_max_row_major_outside_background'
BOX_RULE = 'tight_xyxy_inclusive_pixel_centers'


def oracle_prompts(mask):
    """Return point (x,y) and inclusive box (xmin,ymin,xmax,ymax), or None.

    EDT uses Euclidean distances between pixel centers. Explicit zero padding
    makes the image exterior background, including all-foreground masks.
    NumPy's row-major argmax breaks ties by row, then column. No randomness,
    erosion, component filtering, expansion or model feedback is involved.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.isin(mask, (0, 1)).all():
        raise ValueError('Expected a nonempty HW binary mask')
    foreground = mask.astype(bool)
    if not foreground.any():
        return None
    distances = distance_transform_edt(np.pad(foreground, 1, constant_values=False))[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(distances), foreground.shape)
    ys, xs = np.nonzero(foreground)
    return {'point': [int(x), int(y)],
            'box': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}


def select_candidate(masks, qualities, shape):
    """Select only by SAM's predicted quality; ground truth is not accepted."""
    masks, qualities = np.asarray(masks), np.asarray(qualities)
    if masks.ndim != 3 or masks.shape[1:] != tuple(shape) or masks.shape[0] < 1:
        raise ValueError('SAM must return candidate masks at original HW')
    if qualities.shape != (len(masks),) or not np.isfinite(qualities).all() or not np.isfinite(masks).all():
        raise ValueError('Invalid SAM mask candidates or predicted quality scores')
    index = int(np.argmax(qualities))
    return masks[index], index, qualities.astype(float).tolist()
