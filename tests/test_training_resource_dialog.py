"""Capacity display and explicit-consent behavior of the resource dialog."""

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from annotator import i18n
from annotator.ui.training_resources import TrainingResourceEstimateDialog, format_memory
from rootstats.ml.run.resources import MemoryEstimate, TrainingResourceEstimate

GIB = 1024**3


@pytest.fixture
def app():
    application = QApplication.instance() or QApplication([])
    language = i18n.current_language()
    yield application
    i18n.set_language(language)


def estimate(free=4 * GIB, gpus=()):
    return TrainingResourceEstimate(
        "unet", 100, (512, 512), 4, 100, 400, 800, GIB, 2 * GIB,
        MemoryEstimate("RAM", 2 * GIB, free, 8 * GIB), gpus,
    )


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("free,status", [(4 * GIB, "available"), (int(2.2 * GIB), "tight"), (GIB, "insufficient"), (None, "unknown")])
def test_status_balance_and_independent_gpu_cards(app, language, free, status):
    i18n.set_language(language)
    gpu = MemoryEstimate("cuda:2", GIB, 4 * GIB, 8 * GIB)
    dialog = TrainingResourceEstimateDialog(estimate(free, (gpu,)))
    assert dialog.summary.text() == i18n.tr("resource_ui_" + status)
    assert len(dialog.cards) == 2
    assert dialog.cards[1].balance.text() == "3.00 GiB"
    assert dialog.cards[1].bar.value() == 250
    card = dialog.cards[0]
    if free is None:
        assert card.bar.isHidden()
        assert card.ratio.text() == i18n.tr("resource_ui_no_reading")
    elif free == GIB:
        assert card.bar.value() == 1000
        assert "200.0%" in card.ratio.text()
        assert card.balance.text() == "1.00 GiB"
    else:
        assert card.balance.text() == format_memory(free - 2 * GIB)
    dialog.close()


def test_zero_capacity_small_units_and_details(app):
    dialog = TrainingResourceEstimateDialog(estimate(0))
    assert dialog.cards[0].bar.isHidden()
    assert dialog.cards[0].ratio.text() == i18n.tr("resource_ui_zero_free")
    assert dialog.cards[0].balance.text() == "2.00 GiB"
    assert format_memory(1024**2) == "1.00 MiB"
    assert format_memory(0) == "0.00 MiB"
    assert dialog.details.isHidden()
    dialog.details_toggle.click()
    assert not dialog.details.isHidden()
    dialog.details_toggle.click()
    assert dialog.details.isHidden()
    dialog.close()


@pytest.mark.parametrize("action", ["escape", "close", "back", "enter", "start"])
def test_only_explicit_start_accepts(app, action):
    dialog = TrainingResourceEstimateDialog(estimate(GIB), confirm_start=True)
    dialog.show()
    app.processEvents()
    assert dialog.back_button.isDefault()
    if action == "escape":
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
    elif action == "enter":
        QTest.keyClick(dialog, Qt.Key.Key_Return)
    elif action == "close":
        dialog.close()
    elif action == "back":
        dialog.back_button.click()
    else:
        dialog.start_button.click()
    assert dialog.result() == (QDialog.DialogCode.Accepted if action == "start" else QDialog.DialogCode.Rejected)
    dialog.close()


@pytest.mark.parametrize("language", ["ja", "en"])
def test_small_window_keeps_buttons_visible_and_scrolls_details(app, language):
    i18n.set_language(language)
    gpu = MemoryEstimate("cuda:0", 10 * GIB, GIB, 12 * GIB)
    dialog = TrainingResourceEstimateDialog(estimate(GIB, (gpu, replace(gpu, name="cuda:1"))), confirm_start=True)
    dialog.resize(400, 360)
    dialog.show()
    dialog.details_toggle.click()
    app.processEvents()
    assert dialog.scroll.verticalScrollBar().maximum() > 0
    assert dialog.rect().contains(dialog.buttons.geometry())
    assert dialog.scroll.geometry().bottom() < dialog.buttons.geometry().top()
    assert dialog.scroll.horizontalScrollBar().maximum() == 0
    dialog.close()


def test_dynamic_translation_keys_exist(app):
    suffixes = ("available", "tight", "insufficient", "unknown", "parameters", "weights", "optimizer", "activations", "dataset")
    for messages in i18n._MESSAGES.values():
        assert all("resource_ui_" + key in messages for key in suffixes)
