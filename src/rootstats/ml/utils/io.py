import subprocess
import typing
import webbrowser

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter


def write_tfevents(model: nn.Module, sample_input: typing.Any, out_path: str) -> None:
    """
    Write tfevent files into the directory.

    Parameters
    ----------
    model: nn.Module
    sample_input: typing.Any
    out_path: str
    """

    # Create SummaryWriter of the TensorBoard
    writer = SummaryWriter(out_path)

    # Add computational graph
    writer.add_graph(model, sample_input)
    writer.close()


def open_tfevents(path: str) -> None:
    """
    Open tfevent files in the directory with the default browser.

    Parameters
    ----------
    path: str
        directory path
    """
    subprocess.run(f"tensorboard --logdir={path}")
    webbrowser.open("http://localhost:6006/")


def export_onnx(model: nn.Module, sample_input: typing.Any, out_path: str) -> None:
    """
    export given model as ONNX (Open Neural Network Exchange).

    Parameters
    ----------
    model: nn.Module
    sample_input: typing.Any
    out_path: str
    """

    torch.onnx.export(model, sample_input, f"{out_path}/model.onnx", verbose=True)
