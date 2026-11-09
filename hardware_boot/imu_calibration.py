"""Construct the SMPL frame from an explicit root sensor mounting axis."""

import torch


ROOT_FORWARD_AXES = ('x', '-x', 'y', '-y', 'z', '-z')


def world_to_smpl_from_root(root_orientation, forward_axis):
    """Use world +Z as up and the projected sensor axis as body forward."""
    if forward_axis not in ROOT_FORWARD_AXES:
        raise ValueError(f'Unknown root forward axis: {forward_axis}')
    if root_orientation.shape != (3, 3) or not torch.isfinite(root_orientation).all():
        raise ValueError('Root orientation must be a finite 3x3 rotation matrix')
    axis = root_orientation.new_zeros(3)
    axis['xyz'.index(forward_axis[-1])] = -1 if forward_axis.startswith('-') else 1
    forward = root_orientation @ axis
    up = root_orientation.new_tensor([0, 0, 1])
    forward = forward - (forward @ up) * up
    length = torch.linalg.vector_norm(forward)
    if length < 1e-3:
        raise ValueError('Root forward axis is nearly vertical; check sensor mounting and selected axis')
    forward = forward / length
    right = torch.linalg.cross(up, forward)
    return torch.stack((right, up, forward), dim=1).t()
