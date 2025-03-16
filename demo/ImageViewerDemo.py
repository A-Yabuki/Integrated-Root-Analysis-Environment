from PySide6.QtWidgets import QApplication
from lib.ui.widgets.image_viewer import ImageViewer

if __name__ == "__main__":
    app = QApplication([])
    viewer = ImageViewer()
    viewer.load_image("./demo/TestImage/R.png")
    viewer.show()
    app.exec()
