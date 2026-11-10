"""Layout safeguards for system fonts, wrapped status text and short screens."""
from PySide6 import QtCore, QtWidgets


class ReadableLayout(QtCore.QObject):
    def __init__(self, root, scroll_dialog=False):
        super().__init__(root)
        self.root = root
        self.scroll_dialog = scroll_dialog
        self.wrapped = False
        self.pending = False
        root.installEventFilter(self)
        if hasattr(root, "content_layout"):
            root.content_layout.parentWidget().installEventFilter(self)
        for widget in root.findChildren(QtWidgets.QWidget):
            if isinstance(widget, QtWidgets.QLabel) and widget.wordWrap():
                widget.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred,
                                     QtWidgets.QSizePolicy.Policy.Minimum)
                widget.installEventFilter(self)
            elif isinstance(widget, (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox,
                                     QtWidgets.QPushButton)):
                widget.setMinimumHeight(widget.sizeHint().height())
        for form in root.findChildren(QtWidgets.QFormLayout):
            form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        if root.layout() is not None and not scroll_dialog:
            root.layout().setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)

    def eventFilter(self, obj, event):
        if event.type() in (QtCore.QEvent.Type.Resize, QtCore.QEvent.Type.Show,
                            QtCore.QEvent.Type.LayoutRequest) and not self.pending:
            self.pending = True
            QtCore.QTimer.singleShot(0, self.refresh)
        return False

    def refresh(self):
        self.pending = False
        for label in self.root.findChildren(QtWidgets.QLabel):
            if label.wordWrap() and label.width() > 0:
                height = label.heightForWidth(label.width())
                if height > 0 and label.minimumHeight() != height:
                    label.setMinimumHeight(height)


def make_readable(root, *, scroll_dialog=False):
    root._readable_layout = ReadableLayout(root, scroll_dialog)


def scrollable_layout(dialog):
    outer = QtWidgets.QVBoxLayout(dialog)
    outer.setContentsMargins(0, 0, 0, 0)
    content = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(content)
    layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(content)
    outer.addWidget(scroll)
    dialog.content_layout = layout
    dialog.readability_scroll = scroll
    return layout
