"""
This module provides a thumbnail item for a graphics view.

This module provides:
- A thumbnail item that displays an image thumbnail with a caption.
- A hover effect when the mouse is over the thumbnail.
- A selection effect when the thumbnail is selected.
- A drag and drop effect when the thumbnail is dragged.
- A context menu effect when the thumbnail is right-clicked.
"""

import os
import hashlib
from pathlib import Path
from typing import Optional, Dict
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt


class ThumbnailItem(Qtw.QGraphicsItem):
    """
    A graphics item that displays an image thumbnail with a caption.
    
    Parameters
    ----------
    pixmap : QPixmap
        The image to display as thumbnail
    text : str
        The caption text (typically filename)
    parent : QGraphicsItem, optional
        The parent graphics item
    """
    
    def __init__(self, pixmap: Qtg.QPixmap, text: str, parent: Optional[Qtw.QGraphicsItem] = None) -> None:
        super().__init__(parent)
        
        # Configure item properties
        self.setAcceptHoverEvents(True)
        self.setFlag(Qtw.QGraphicsItem.ItemIsSelectable)
        
        # Store thumbnail and text
        self._pixmap = pixmap.scaled(100, 100, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._text = text
        self._hover = False
        
        # Calculate bounding rectangle
        self._bound = Qtc.QRectF(0, 0, 120, 140)  # Space for thumbnail and text
        
    def boundingRect(self) -> Qtc.QRectF:
        """Return the bounding rectangle of the item."""
        return self._bound
        
    def paint(self, painter: Qtg.QPainter, option: Qtw.QStyleOptionGraphicsItem, widget: Optional[Qtw.QWidget] = None) -> None:
        """
        Paint the thumbnail and caption.
        
        Parameters
        ----------
        painter : QPainter
            The painter to use for drawing
        option : QStyleOptionGraphicsItem
            Style options for painting
        widget : QWidget, optional
            The widget being painted on
        """
        # Draw selection background if selected
        if self.isSelected():
            painter.fillRect(self.boundingRect(), Qtg.QColor(0, 120, 215, 127))
            
        # Draw hover effect
        elif self._hover:
            painter.fillRect(self.boundingRect(), Qtg.QColor(0, 120, 215, 31))
            
        # Calculate thumbnail position (centered)
        x = (self._bound.width() - self._pixmap.width()) / 2
        y = 10
        
        # Draw thumbnail
        painter.drawPixmap(x, y, self._pixmap)
        
        # Draw text below thumbnail
        text_rect = Qtc.QRectF(0, y + self._pixmap.height() + 5, 
                              self._bound.width(), 30)
        painter.drawText(text_rect, Qt.AlignHCenter | Qt.AlignTop, 
                        Qtg.QFontMetrics(painter.font()).elidedText(
                            self._text, Qt.ElideMiddle, int(self._bound.width() - 10)))
                            
    def hoverEnterEvent(self, event: Qtw.QGraphicsSceneHoverEvent) -> None:
        """
        Handle hover enter events.
        
        Parameters
        ----------
        event : QGraphicsSceneHoverEvent
            The hover event
        """
        self._hover = True
        self.update()
        event.accept()
        
    def hoverLeaveEvent(self, event: Qtw.QGraphicsSceneHoverEvent) -> None:
        """
        Handle hover leave events.
        
        Parameters
        ----------
        event : QGraphicsSceneHoverEvent
            The hover event
        """
        self._hover = False
        self.update()
        event.accept()



class ThumbnailCache:
    """
    Cache manager for image thumbnails.
    
    This class manages the creation and storage of thumbnail images to improve
    loading performance for frequently accessed images.
    
    Parameters
    ----------
    cache_dir : str, optional
        The directory to store the thumbnail cache.
        Default is ".thumbnail_cache" in the current working directory.
    """
    
    def __init__(self, cache_dir: str = ".thumbnail_cache"):
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(exist_ok=True)
        self._memory_cache: Dict[str, Qtg.QPixmap] = {}
        
    def get_thumbnail(self, image_path: Path, size: tuple[int, int]) -> Optional[Qtg.QPixmap]:
        """
        Get thumbnail from cache if it exists.
        
        Parameters
        ----------
        image_path : Path
            The path to the image
        size : tuple[int, int]
            The size of the thumbnail

        Returns
        -------
        Optional[Qtg.QPixmap]
            The thumbnail if it exists, otherwise None
        """
        cache_key = self._create_cache_key(image_path, size)
        
        # Check memory cache first
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]
            
        # Check disk cache
        cache_path = self._cache_dir / cache_key
        if cache_path.exists():
            pixmap = Qtg.QPixmap(str(cache_path))
            self._memory_cache[cache_key] = pixmap
            return pixmap
            
        return None
        
    def store_thumbnail(self, image_path: Path, thumbnail: Qtg.QPixmap, size: tuple[int, int]) -> None:
        """
        Store thumbnail in cache.
        
        Parameters
        ----------
        image_path : Path
            The path to the image
        thumbnail : QPixmap
            The thumbnail to store
        size : tuple[int, int]
            The size of the thumbnail
        """
        cache_key = self._create_cache_key(image_path, size)
        
        # Store in memory cache
        self._memory_cache[cache_key] = thumbnail
        
        # Store on disk
        cache_path = self._cache_dir / cache_key
        thumbnail.save(str(cache_path), "PNG")
        
    def clear_cache(self) -> None:
        """
        Clear the thumbnail cache.
        """
        for cache_path in self._cache_dir.glob("*.png"):
            cache_path.unlink()

        self._memory_cache.clear()

    def _create_cache_key(self, image_path: Path, size: tuple[int, int]) -> str:
        """
        Create unique cache key based on image path and modification time.
        
        Parameters
        ----------
        image_path : Path
            The path to the image
        size : tuple[int, int]
            The size of the thumbnail

        Returns
        -------
        str
            The cache key
        """
        mtime = os.path.getmtime(image_path)
        key = f"{image_path}_{mtime}_{size[0]}x{size[1]}"
        return hashlib.md5(key.encode()).hexdigest() + ".png"
