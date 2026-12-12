"""Integrated offline Robot Assistant chatbot panel (styled after the paper UI)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from chatbot.chatbot_engine import ChatbotEngine


class ChatbotPanel(QWidget):
    """Dark conversational Robot Assistant dockable beside the 3D simulator."""

    command_executed = Signal()

    def __init__(self, chatbot: ChatbotEngine, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.chatbot = chatbot
        self._build_ui()
        self._append_message(
            "ROBOT",
            "Multi-sensor fusion simulator ready. I can navigate to Points A–D or Base, "
            "enable/disable individual sensors, report battery/position/fusion status, and export results. "
            'Try "Go to Point A" or "Disable LiDAR".',
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Header
        hdr = QFrame()
        hdr.setObjectName("Card")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(10, 8, 10, 8)
        dot = QLabel("●")
        dot.setStyleSheet("color: #10b981; font-size: 13px;")
        title = QLabel("Robot Assistant")
        title.setStyleSheet("font-weight: 700; color: #f8fafc; font-size: 13px;")
        hl.addWidget(dot)
        hl.addWidget(title)
        hl.addStretch()
        root.addWidget(hdr)

        # Scrollable chat log
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.msg_container = QWidget()
        self.msg_layout = QVBoxLayout(self.msg_container)
        self.msg_layout.setContentsMargins(4, 4, 4, 4)
        self.msg_layout.setSpacing(8)
        self.msg_layout.addStretch()
        self.scroll.setWidget(self.msg_container)
        root.addWidget(self.scroll, stretch=1)

        # Quick suggestion chips
        chips_row1 = QHBoxLayout()
        chips_row1.setSpacing(4)
        for label, cmd in (
            ("Go to Point A", "Go to Point A"),
            ("Battery", "Show battery"),
            ("Sensors", "Show sensors"),
            ("Stop", "Stop"),
        ):
            btn = QPushButton(label)
            btn.setStyleSheet("font-size: 11px; padding: 4px 7px;")
            btn.clicked.connect(lambda _=False, c=cmd: self.send_command(c))
            chips_row1.addWidget(btn)
        root.addLayout(chips_row1)

        chips_row2 = QHBoxLayout()
        chips_row2.setSpacing(4)
        for label, cmd in (
            ("Base", "Return to base"),
            ("Disable LiDAR", "Disable LiDAR"),
            ("All Sensors", "Use all sensors"),
            ("Help", "help"),
        ):
            btn = QPushButton(label)
            btn.setStyleSheet("font-size: 11px; padding: 4px 7px;")
            btn.clicked.connect(lambda _=False, c=cmd: self.send_command(c))
            chips_row2.addWidget(btn)
        root.addLayout(chips_row2)

        # Input box + Send
        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Command or question...")
        self.input_edit.returnPressed.connect(self._on_send_clicked)
        btn_send = QPushButton("Send")
        btn_send.setObjectName("PrimaryButton")
        btn_send.clicked.connect(self._on_send_clicked)
        input_row.addWidget(self.input_edit, stretch=1)
        input_row.addWidget(btn_send)
        root.addLayout(input_row)

    def _on_send_clicked(self) -> None:
        text = self.input_edit.text().strip()
        if not text:
            return
        self.input_edit.clear()
        self.send_command(text)

    def send_command(self, text: str) -> None:
        self._append_message("USER", text)
        res = self.chatbot.handle_message(text)
        self._append_message("ROBOT", res.message, ok=res.ok)
        self.command_executed.emit()

    def _append_message(self, sender: str, text: str, *, ok: bool = True) -> None:
        bubble = QFrame()
        if sender == "USER":
            bubble.setStyleSheet(
                "QFrame { background-color: #1e293b; border: 1px solid #334155; border-radius: 8px; }"
            )
        else:
            border = "#243244" if ok else "#7f1d1d"
            bubble.setStyleSheet(
                f"QFrame {{ background-color: #111b2a; border: 1px solid {border}; border-radius: 8px; }}"
            )
        bl = QVBoxLayout(bubble)
        bl.setContentsMargins(9, 6, 9, 6)
        bl.setSpacing(2)

        if sender == "ROBOT":
            tag = QLabel("ROBOT")
            tag.setStyleSheet("font-size: 10px; font-weight: 700; color: #38bdf8;")
            bl.addWidget(tag)

        msg = QLabel(text)
        msg.setWordWrap(True)
        msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        msg.setStyleSheet("font-size: 12px; color: #e2e8f0;")
        bl.addWidget(msg)

        # Insert before trailing stretch
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, bubble)
        self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum())
