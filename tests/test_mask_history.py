import numpy as np

from annotator.mask_history import MaskHistory


def test_mask_history_undoes_and_redoes_one_logical_edit() -> None:
    history = MaskHistory()
    mask = np.zeros((4, 4), dtype=np.uint8)

    history.begin(mask)
    mask[1:3, 1:3] = 2

    assert history.commit(mask)
    assert history.can_undo
    previous = history.undo(mask)
    assert previous is not None
    assert np.array_equal(previous, np.zeros((4, 4), dtype=np.uint8))
    assert history.can_redo

    restored = history.redo(previous)
    assert restored is not None
    assert np.array_equal(restored, mask)


def test_new_edit_after_undo_clears_redo_history() -> None:
    history = MaskHistory()
    mask = np.zeros((2, 2), dtype=np.uint8)
    history.begin(mask)
    mask[0, 0] = 1
    history.commit(mask)
    previous = history.undo(mask)
    assert previous is not None

    history.begin(previous)
    previous[1, 1] = 2
    history.commit(previous)

    assert not history.can_redo


def test_no_op_edit_does_not_create_history() -> None:
    history = MaskHistory()
    mask = np.zeros((2, 2), dtype=np.uint8)

    history.begin(mask)

    assert not history.commit(mask)
    assert not history.can_undo
