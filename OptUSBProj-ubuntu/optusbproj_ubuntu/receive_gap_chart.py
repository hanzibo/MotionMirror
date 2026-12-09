"""Probability histogram for the selected IMU's completed receive intervals."""

from PySide6 import QtCore, QtGui, QtWidgets

from wt901.receive_stats import GAP_BIN_LIMITS


class ReceiveGapChart(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(164)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.setAccessibleName("收包间隔分布")
        self.setToolTip("每根柱表示落在上一刻度与当前刻度之间的收包间隔占比。"
                        "蓝色为设定周期以内，橙色为超过设定周期。")
        self._period_ms = None
        self._counts = ()

    def sizeHint(self):
        return QtCore.QSize(480, 164)

    def set_distribution(self, period_ms, counts):
        if (period_ms, counts) != (self._period_ms, self._counts):
            self._period_ms, self._counts = period_ms, counts
            self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        palette = self.palette()
        text = palette.text().color()
        painter.fillRect(self.rect(), palette.base())
        painter.setPen(text)
        total = sum(self._counts)
        painter.drawText(10, 19, f"收包间隔分布 · {total:,} 个间隔")
        center = QtCore.Qt.AlignmentFlag.AlignCenter
        if not total:
            painter.drawText(self.rect().adjusted(0, 22, 0, 0), center, "等待至少两包数据")
            return
        painter.drawText(self.rect().adjusted(0, 0, -10, 0),
                         QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignTop,
                         "虚线为设定周期")

        plot = QtCore.QRectF(44, 43, self.width() - 72, self.height() - 78)
        step = plot.width() / len(self._counts)
        for percent in (0, 25, 50, 75, 100):
            y = plot.bottom() - plot.height() * percent / 100
            line = QtGui.QColor(text)
            line.setAlpha(55)
            painter.setPen(line)
            painter.drawLine(QtCore.QPointF(plot.left(), y), QtCore.QPointF(plot.right(), y))
            painter.setPen(text)
            painter.drawText(QtCore.QRectF(2, y - 8, 37, 16),
                             center, f"{percent}%")

        cutoff = GAP_BIN_LIMITS.index(100) + 1
        for index, count in enumerate(self._counts):
            x = plot.left() + step * index
            percent = 100 * count / total
            height = max(1, plot.height() * percent / 100) if count else 0
            color = QtGui.QColor("#3399d6" if index < cutoff else "#e68b3c")
            if height:
                painter.fillRect(QtCore.QRectF(x + step * .12, plot.bottom() - height,
                                              step * .76, height), color)
                label = f"{percent:.1f}" if percent >= .1 else "<0.1"
                painter.drawText(QtCore.QRectF(x, plot.bottom() - height - 17, step, 16),
                                 center, label)
            bound = self._period_ms * GAP_BIN_LIMITS[min(index, len(GAP_BIN_LIMITS) - 1)] / 100
            prefix = "≤" if index < len(GAP_BIN_LIMITS) else ">"
            painter.drawText(QtCore.QRectF(x, plot.bottom() + 3, step, 18),
                             center, f"{prefix}{bound:g}")

        deadline = plot.left() + cutoff * step
        pen = QtGui.QPen(text, 1, QtCore.Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(QtCore.QPointF(deadline, plot.top()), QtCore.QPointF(deadline, plot.bottom()))
        painter.setPen(text)
        painter.drawText(QtCore.QRectF(plot.right(), plot.bottom() + 3, 28, 18), center, "ms")
