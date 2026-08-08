"""Human-readable summaries of PyTorch model structure."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class ModuleStructure:
    """One module in a hierarchical model summary.

    Parameters
    ----------
    name:
        Attribute name of the module within its parent.
    type_name:
        Python class name of the module.
    own_parameters:
        Parameters registered directly on this module.
    total_parameters:
        Parameters contained in this module and all descendants.
    trainable_parameters:
        Trainable parameters contained in this module and descendants.
    children:
        Immediate child module summaries.
    """

    name: str
    type_name: str
    own_parameters: int
    total_parameters: int
    trainable_parameters: int
    children: tuple[ModuleStructure, ...]


@dataclass(frozen=True)
class ModelStructureSummary:
    """Overview and hierarchical structure of a PyTorch model.

    Parameters
    ----------
    model_type:
        Root model class name.
    total_parameters:
        Total number of unique model parameters.
    trainable_parameters:
        Number of unique parameters updated during training.
    root:
        Root module and all descendants.
    """

    model_type: str
    total_parameters: int
    trainable_parameters: int
    root: ModuleStructure


def summarize_model_structure(model: nn.Module) -> ModelStructureSummary:
    """Create a UI-independent hierarchical model summary.

    Parameters
    ----------
    model:
        PyTorch model to inspect.

    Returns
    -------
    ModelStructureSummary
        Parameter counts and recursive module hierarchy.
    """
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return ModelStructureSummary(
        model_type=type(model).__name__,
        total_parameters=total_parameters,
        trainable_parameters=trainable_parameters,
        root=_summarize_module(model, type(model).__name__),
    )


def _summarize_module(module: nn.Module, name: str) -> ModuleStructure:
    """Recursively summarize one module and its children.

    Parameters
    ----------
    module:
        Module represented by this hierarchy node.
    name:
        Name displayed for the module.

    Returns
    -------
    ModuleStructure
        Recursive module description and parameter counts.
    """
    own = tuple(module.parameters(recurse=False))
    all_parameters = tuple(module.parameters())
    children = tuple(_summarize_module(child, child_name) for child_name, child in module.named_children())
    return ModuleStructure(
        name=name,
        type_name=type(module).__name__,
        own_parameters=sum(parameter.numel() for parameter in own),
        total_parameters=sum(parameter.numel() for parameter in all_parameters),
        trainable_parameters=sum(parameter.numel() for parameter in all_parameters if parameter.requires_grad),
        children=children,
    )
