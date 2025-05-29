import torch
import torch.nn as nn


def load_weight(model: nn.Module, filepath: str, device: str) -> None:
    """
    Load weights from file.
    
    Parameters
    ----------
    model: Module
    filepath: str
    device: str
    
    Returns
    -------
    None
    """
    model.load_state_dict(
        torch.load(filepath, map_location=torch.device(device), weight_only=True),
        strict=False
    )


def save_weight(model: nn.Module, filepath: str) -> None:
    """
    Save weights to file.
    
    Parameters
    ----------
    model: Module
    filepath: str
    
    Returns
    -------
    None
    """
    torch.save(model.state_dict(), filepath)


def init_weight(model: nn.Module) -> None:
    """
    Initialize weights in the given model.
    
    Parameters
    ----------
    model: Module
    
    Returns
    -------
    None
    """
    model.apply(lambda x: nn.init.kaiming_normal_(x.weight))


def freeze_weight(model: nn.Module) -> None:
    """
    Freeze weights in the given model.
    
    Parameters
    ----------
    model: Module
    
    Returns
    -------
    None
    """
    for param in model.parameters():
        param.requires_grad = False
