import torch.nn as nn


def get_norm2d(norm_name: str, in_channels: int, *args, **kwargs) -> nn.Module:
    """
    get a normalization function module specified by given name.

    Parameters
    ----------
    norm_name: str
    in_channels: int

    Returns
    -------
    module: Module
    """
    match norm_name:
        case "instance":
            return nn.InstanceNorm2d(in_channels)

        case "layer":
            return nn.LayerNorm(in_channels, *args, **kwargs)

        case "batch":
            return nn.BatchNorm2d(in_channels)

        case _:
            raise ValueError("Invalid normalization function is given.")
