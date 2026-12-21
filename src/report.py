"""
Simpan output terminal ke file log, supaya hasil run tidak hilang.
"""
import sys
from datetime import datetime
from pathlib import Path


class Tee:
    """Tulis ke terminal dan file sekaligus."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.terminal = sys.__stdout__
        self.file = open(path, "w", encoding="utf-8")

    def write(self, teks):
        self.terminal.write(teks)
        self.file.write(teks)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def waktu_sekarang():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")