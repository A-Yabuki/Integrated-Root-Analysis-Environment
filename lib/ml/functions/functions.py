import os
import torch

def ddp_setup(rank: int, world_size: int):
   """
   Args:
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
