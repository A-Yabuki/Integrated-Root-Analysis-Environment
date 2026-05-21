from functools import reduce
import os
import typing

import numpy as np
import torch

def ddp_setup(rank: int, world_size: int):
    """
    Parameters
    ----------
    rank: Unique identifier of each process
    world_size: Total number of processes
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)


def no_grad(model: torch.nn.Module) -> None:
    """
    if the model doesn't need to calculate backpropagation,
    model.zero_grad() is not recommended because it still consumes memories,
    so alternatively this way is recommended.

    Parameters
    ----------
    model: Module
    """
    for param in model.parameters():
        param.grad = None


def try_gpu(e: torch.Tensor | torch.nn.Module) -> torch.Tensor | torch.nn.Module:
    """
    try to use gpu. If not available, continue to use cpu.
    Parameters
    ----------
    e: Tensor | Module
    
    Returns
    -------
    out: Tensor | Module
    """
    if torch.cuda.is_available():
        # non_blocking...
        # allows cpu to do other tasks
        # while transmitting data between CPU and GPU.
        return e.to('cuda', non_blocking=True)
        
    return e


def safe_cat(xs: typing.Iterable[torch.Tensor], dim: int=1) -> torch.Tensor:
    """
    
    """
    dtype = reduce(torch.promote_types, (x.dtype for x in xs))
    xs = [x.to(dtype) for x in xs]
    return torch.cat(xs, dim=dim)


def get_same_padding_size(in_size: int, kernel_size: int, stride: int) -> int:
    """
    Calculate padding size to be the same as input size.
    
    Parameters
    ----------
    in_size: int
        input size. must be even.
    
    kernel_size: int
        kernel size. must be odd.
    
    stride: int
        stride
        
    Returns
    -------
    padding_size: int
    """
    return ((stride - 1) * in_size - stride + kernel_size) // 2


def get_padding_size(kernel_size: int) -> int:
    """
    Calculate padding size.
    
    Parameters
    ----------
    kernel_size: int
        kernel size. must be odd.
        
    Returns
    -------
    padding_size: int
    """
    return (kernel_size - 1) // 2


def get_out_size(in_size: int, kernel_size: int, stride: int) -> int:
    """
    Calculate output size.
    
    Parameters
    ----------
    in_size: int
        input size. must be even.
    
    kernel_size: int
        kernel size. must be odd.
    
    stride: int
        stride
        
    Returns
    -------
    out_size: int
    """
    return (in_size - (kernel_size - 1)) // stride


def use_deterministic_algo(mode: bool) -> None:
    """
    Sets whether PyTorch operations must use “deterministic” algorithms.

    Parameters
    ----------
    mode: bool
        If True, makes potentially nondeterministic operations switch to a deterministic algorithm
        or throw a runtime error.
        If False, allows nondeterministic operations.
    """

    torch.backends.cudnn.benchmark = not mode
    torch.use_deterministic_algorithms(mode, warn_only=False)


def release_gpu_cache() -> None:
    """
    Release all unoccupied cached memory
    """
    torch.cuda.empty_cache()  # free GPU memory


class EarlyStopping:
    """
    Early stopping to stop training when the validation loss does not improve.

    Parameters
    ----------
    patience : int, optional
        How long to wait after last time validation loss improved (default is 5).
    verbose : bool, optional
        If True, prints a message for each validation loss improvement (default is False).
    delta : float, optional
        Minimum change in the monitored quantity to qualify as an improvement (default is 0.0).
    path : str, optional
        Path for the checkpoint to save the best model (default is 'checkpoint.pt').
    trace_func : callable, optional
        Function to print logging information (default is `print`).

    Attributes
    ----------
    early_stop : bool
        Whether training should be stopped early.
    best_model_state : dict
        State dictionary of the best model.
    """

    def __init__(
        self,
        patience: int = 5,
        verbose: bool = False,
        delta: float = 0.0,
        path: str = 'checkpoint.pt',
        trace_func: typing.Callable[[str], None] = print
    ) -> None:
        self.patience: int = patience
        self.verbose: bool = verbose
        self.counter: int = 0
        self.best_score: float | None = None
        self.early_stop: bool = False
        self.val_loss_min: float = np.inf
        self.delta: float = delta
        self.path: str = path
        self.trace_func: typing.Callable[[str], None] = trace_func
        self.best_model_state: dict | None = None

    def __call__(self, val_loss: float, model: torch.nn.Module) -> None:
        """
        Call this method at the end of each epoch.

        Parameters
        ----------
        val_loss : float
            Current validation loss.
        model : torch.nn.Module
            Model to be saved if validation loss improves.
        """
        score: float = -val_loss

        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} / {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self._save_checkpoint(val_loss, model)
            self.counter = 0

    def _save_checkpoint(self, val_loss: float, model: torch.nn.Module) -> None:
        """
        Save model when validation loss decreases.

        Parameters
        ----------
        val_loss : float
            Current validation loss.
        model : torch.nn.Module
            Model to save.
        """
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} → {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss
        self.best_model_state = model.state_dict()
