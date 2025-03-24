"""
ShortcutManager class to register and manage shortcuts
"""
from typing import Callable
from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QKeySequence, QShortcut


class ShortcutManager:
    """
    ShortcutManager class to register and manage shortcuts
    """
    
    def __init__(self, parent: QWidget):
        self.parent = parent
        self.shortcuts = {}

    def register(self, key: str, action: Callable):
        """
        Register a shortcut key and its action
        Parameters
        ----------
        key: str
            The key sequence to register
        action: Callable
            The action to perform when the key is pressed
        """
        shortcut = QShortcut(QKeySequence(key), self.parent)
        shortcut.activated.connect(action)
        self.shortcuts[key] = shortcut

    def unregister(self, key: str):
        """
        Unregister a shortcut key
        Parameters
        ----------
        key: str
            The key sequence to unregister
        """
        if key in self.shortcuts:
            self.shortcuts[key].setParent(None)
            del self.shortcuts[key]
