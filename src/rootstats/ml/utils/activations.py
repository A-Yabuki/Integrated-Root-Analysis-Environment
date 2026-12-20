import torch
from torch import Tensor


@torch.jit.script
def tanhexp(input_: Tensor) -> Tensor:
    """
    calculate x * tanh(exp(x))
    Parameters
    ----------
    input_: Tensor

    Returns
    -------
    out: Tensor
    """
    return torch.mul(input_, torch.tanh(torch.exp(input_)))
