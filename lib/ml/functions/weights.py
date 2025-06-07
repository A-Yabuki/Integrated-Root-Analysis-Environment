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
    Initialize weights in the given model using He initialization.
    
    Parameters
    ----------
    model: Module
    
    Returns
    -------
    None
    """
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    model.apply(_init_weights)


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
