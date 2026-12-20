import torch.nn as nn

from rootstats.ml.utils.model_summary import summarize_model_structure


def test_model_structure_summary_counts_parameters_and_children() -> None:
    model = nn.Sequential(
        nn.Linear(4, 3),
        nn.ReLU(),
        nn.Linear(3, 2, bias=False),
    )
    model[2].weight.requires_grad_(False)

    summary = summarize_model_structure(model)

    assert summary.model_type == "Sequential"
    assert summary.total_parameters == 21
    assert summary.trainable_parameters == 15
    assert [child.type_name for child in summary.root.children] == ["Linear", "ReLU", "Linear"]
    assert summary.root.children[0].own_parameters == 15
    assert summary.root.children[2].trainable_parameters == 0
