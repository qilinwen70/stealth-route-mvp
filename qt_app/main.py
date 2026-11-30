#!/usr/bin/env python3
import os
import sys

from PyQt5 import QtCore, QtGui, QtWidgets

ROOT = "/home/wql/stealth_route_mvp"


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("隐蔽路由项目控制台")
        self.resize(1020, 720)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        secret_row = QtWidgets.QHBoxLayout()
        secret_row.addWidget(QtWidgets.QLabel("秘密消息"))
        self.secret = QtWidgets.QLineEdit("HELLO STEALTH ROUTE")
        secret_row.addWidget(self.secret)
        layout.addLayout(secret_row)

        button_row = QtWidgets.QHBoxLayout()
        for text, key in [
            ("运行 C++ 隐写", "cpp"),
            ("运行评估", "eval"),
            ("生成图表", "plots"),
            ("运行 Mininet", "mininet"),
        ]:
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _, k=key: self.run(k))
            button_row.addWidget(btn)
        layout.addLayout(button_row)

        self.out = QtWidgets.QTextEdit()
        self.out.setReadOnly(True)
        layout.addWidget(self.out, 1)

        self.img = QtWidgets.QLabel()
        self.img.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.img)

        self.proc = None
        self.show_plots()

    def run(self, key):
        if key == "cpp":
            cmd = 'make >/dev/null && ./build/stealth_route_mvp --secret "{}"'.format(self.secret.text())
        elif key == "eval":
            cmd = (
                ".venv/bin/python ml/recalibrate_eval.py "
                "--real datasets/real_traffic.csv "
                "--generated datasets/ipd_markov_generated.csv "
                "--report results/web_eval.json"
            )
        elif key == "plots":
            cmd = ".venv/bin/python ml/make_plots.py"
        else:
            cmd = "sudo -n python2 mininet/stego_test.py"

        self.out.clear()
        self.out.append(">>> " + cmd)
        self.proc = QtCore.QProcess(self)
        self.proc.setWorkingDirectory(ROOT)
        self.proc.finished.connect(lambda: self.finished(key))
        self.proc.readyReadStandardOutput.connect(
            lambda: self.out.append(
                bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
            )
        )
        self.proc.readyReadStandardError.connect(
            lambda: self.out.append(
                bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")
            )
        )
        self.proc.start("/bin/bash", ["-c", cmd])

    def finished(self, key):
        self.out.append("--- 完成 ---")
        if key in ("plots", "mininet"):
            self.show_plots()

    def show_plots(self):
        fig_dir = os.path.join(ROOT, "results", "figures")
        names = ["fig1_replay_jitter.png", "fig2_ipd_z.png", "fig3_ipd_hist.png"]
        pixmaps = []
        for name in names:
            path = os.path.join(fig_dir, name)
            if os.path.exists(path):
                pixmaps.append(QtGui.QPixmap(path))
        if not pixmaps:
            self.img.setText("暂无图表，请点击“生成图表”")
            return
        width = sum(p.width() for p in pixmaps)
        height = max(p.height() for p in pixmaps)
        canvas = QtGui.QPixmap(width, height)
        canvas.fill(QtCore.Qt.white)
        painter = QtGui.QPainter(canvas)
        x = 0
        for pm in pixmaps:
            painter.drawPixmap(x, 0, pm)
            x += pm.width()
        painter.end()
        self.img.setPixmap(canvas.scaledToWidth(980, QtCore.Qt.SmoothTransformation))


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
