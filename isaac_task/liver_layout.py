"""NumPy layout for a liver mesh sampled in tissue axes."""

import numpy as np


def liver_instance_translations(
    surface_rcm_m: np.ndarray,
    entry_offset_tissue_m: np.ndarray,
    rotation_liver_to_tissue: np.ndarray,
    anchor_liver_m: np.ndarray,
) -> np.ndarray:
    """Place the rotated mesh at each sampled surface center, returning RCM meters."""
    entry_tissue_m = anchor_liver_m @ rotation_liver_to_tissue.T + entry_offset_tissue_m
    return surface_rcm_m - entry_tissue_m
