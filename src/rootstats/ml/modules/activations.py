import torch
import torch.nn as nn


class TanhExp(nn.Module):
    def __init__(self) -> None:
        """
        Tanh Exponential Activation Function

        out = x * tanh(exp(x))
        """
        super().__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Feed forward

        Parameters
        ----------
        input: Tensor

        Returns
        -------
        out: Tensor
        """
        return torch.mul(input, torch.tanh(torch.exp(input)))


def get_act(act_name: str, *args, **kwargs) -> nn.Module:
    match act_name:
        case "relu":
            return nn.ReLU(*args, **kwargs)

        case "leaky_relu":
            return nn.LeakyReLU(*args, **kwargs)

        case "gelu":
            return nn.GELU(*args, **kwargs)

        case "prelu":
            return nn.PReLU(*args, **kwargs)

        case "tanh":
            return nn.Tanh(*args, **kwargs)

        case "tanhexp":
            return TanhExp()
