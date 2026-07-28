import torch.nn as nn


def get_norm2d(norm_name: str, in_channels: int, *args, **kwargs) -> nn.Module:
    """Create a normalization layer for ``BCHW`` feature tensors.

    Parameters
    ----------
    norm_name:
        Normalization identifier: ``"batch"``, ``"group"``, ``"instance"``,
        or ``"layer"``.
    in_channels:
        Number of feature channels.
    *args, **kwargs:
        Additional arguments forwarded to GroupNorm-based implementations.

    Returns
    -------
    torch.nn.Module
        Configured normalization layer.

    Raises
    ------
    ValueError
        If ``norm_name`` is unsupported.
    """
    match norm_name:
        case "instance":
            return nn.InstanceNorm2d(in_channels, affine=True)

        case "layer":
            # GroupNorm with one group is channel-wise LayerNorm for BCHW
            # tensors and does not require a fixed spatial resolution.
            return nn.GroupNorm(1, in_channels, *args, **kwargs)

        case "batch":
            return nn.BatchNorm2d(in_channels)

        case "group":
            group_count = min(32, in_channels)
            while in_channels % group_count != 0:
                group_count -= 1
            return nn.GroupNorm(group_count, in_channels, *args, **kwargs)

        case _:
            raise ValueError(f"Unsupported 2D normalization: {norm_name}")
