import logging
import sys
import os
from datetime import datetime

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-30s | %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"

# Log buffer for Streamlit UI
class LogBufferHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.buffer = []

    def emit(self, record):
        self.buffer.append(self.format(record))
        if len(self.buffer) > 500:
            self.buffer = self.buffer[-250:]

_log_buffer_handler = LogBufferHandler()
_log_buffer_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))

def setup_logging(level=logging.INFO):
    """Configure application-wide logging"""
    root = logging.getLogger()
    root.setLevel(level)

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
    root.addHandler(console)

    # File handler
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"app_{datetime.now().strftime('%Y%m%d')}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
    root.addHandler(file_handler)

    # Buffer handler (for UI display)
    root.addHandler(_log_buffer_handler)

    return root

def get_log_buffer():
    """Return recent log entries for UI display"""
    return _log_buffer_handler.buffer[-100:]

def get_log_display_html():
    """Get logs formatted for Streamlit display"""
    entries = get_log_buffer()
    if not entries:
        return "<div style='color:#666; padding:8px;'>No log entries yet.</div>"
    lines = []
    for entry in entries[-30:]:
        color = "#F5F5F7"
        if "ERROR" in entry:
            color = "#FF6B6B"
        elif "WARNING" in entry:
            color = "#FFB800"
        elif "INFO" in entry:
            color = "#EAFC26"
        lines.append(f"<div style='color:{color}; font-family:monospace; font-size:11px; padding:1px 0;'>{entry}</div>")
    return "".join(lines)
