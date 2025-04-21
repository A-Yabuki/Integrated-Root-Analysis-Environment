import torch
import torch.nn as nn
import pytest
from lib.ml.functions.functions import EarlyStopping

# Dummy model for testing
class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

def test_early_stopping_stops_training(tmp_path):
    model = DummyModel()
    checkpoint_path = tmp_path / "model.pt"
    
    early_stopping = EarlyStopping(patience=2, verbose=True, path=str(checkpoint_path))

    val_losses = [0.5, 0.4, 0.35, 0.36, 0.37, 0.38]  # best is at index 2

    stopped_epoch = None
    for epoch, loss in enumerate(val_losses, start=1):
        early_stopping(loss, model)
        if early_stopping.early_stop:
            stopped_epoch = epoch
            break

    assert early_stopping.early_stop is True
    assert stopped_epoch == 5  # should stop after 2 non-improving epochs (index 3, 4, 5)
    assert checkpoint_path.exists()

def test_early_stopping_saves_best_model(tmp_path):
    model = DummyModel()
    checkpoint_path = tmp_path / "best_model.pt"

    early_stopping = EarlyStopping(patience=3, verbose=True, path=str(checkpoint_path))

    val_losses = [0.4, 0.3, 0.35, 0.32, 0.34]
    for loss in val_losses:
        early_stopping(loss, model)

    assert checkpoint_path.exists()

    # Load and compare state dicts
    loaded_state = torch.load(checkpoint_path)
    for k in model.state_dict():
        assert k in loaded_state

def test_no_early_stop_when_improving(tmp_path):
    model = DummyModel()
    checkpoint_path = tmp_path / "model.pt"
    
    early_stopping = EarlyStopping(patience=3, verbose=False, path=str(checkpoint_path))

    val_losses = [0.5, 0.4, 0.3, 0.2, 0.1]  # Always improving

    for loss in val_losses:
        early_stopping(loss, model)

    assert early_stopping.early_stop is False
    assert early_stopping.val_loss_min == 0.1
