"""
logger.py — Ghi nhật ký cảnh báo theo từng chuyến đi vào SQLite,
            xuất Excel khi kết thúc chuyến.
"""

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional


DATA_DIR = Path("logs")
DATA_DIR.mkdir(exist_ok=True)
DATABASE_FILE = DATA_DIR / "drowsy_log.db"


class TripLogger:
    def __init__(self):
        self._conn = sqlite3.connect(str(DATABASE_FILE), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._trip_id: Optional[int] = None
        self._trip_start: Optional[datetime] = None
        self._create_tables()

    # ─────────────────────────── INIT ───────────────────────────

    def _create_tables(self):
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at       TEXT,
                    ended_at         TEXT,
                    duration_seconds REAL    DEFAULT 0,
                    drowsy_count     INTEGER DEFAULT 0,
                    yawn_count       INTEGER DEFAULT 0,
                    hand_cover_count INTEGER DEFAULT 0,
                    head_drop_count  INTEGER DEFAULT 0,
                    phone_count      INTEGER DEFAULT 0,
                    smoking_count    INTEGER DEFAULT 0,
                    total_warnings   INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS warnings (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id   INTEGER,
                    timestamp    TEXT,
                    warning_type TEXT,
                    severity     TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );
            """)

    # ─────────────────────────── SESSION ───────────────────────────

    def begin_trip(self):
        self._trip_start = datetime.now()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO sessions (started_at) VALUES (?)",
                (self._trip_start.isoformat(),),
            )
            self._conn.commit()
            self._trip_id = cur.lastrowid

    def record_alert(self, alert_type: str, level: str = "CAO"):
        if self._trip_id is None:
            return
        _COL_MAP = {
            "BUỒN NGỦ":   "drowsy_count",
            "NGÁP":        "yawn_count",
            "CHE MIỆNG":   "hand_cover_count",
            "GỤC ĐẦU":    "head_drop_count",
            "ĐIỆN THOẠI": "phone_count",
            "HÚT THUỐC":  "smoking_count",
        }
        col = _COL_MAP.get(alert_type, "total_warnings")
        with self._lock:
            self._conn.execute(
                "INSERT INTO warnings (session_id, timestamp, warning_type, severity) "
                "VALUES (?, ?, ?, ?)",
                (self._trip_id, datetime.now().isoformat(), alert_type, level),
            )
            self._conn.execute(
                f"UPDATE sessions SET {col} = {col} + 1, "
                f"total_warnings = total_warnings + 1 WHERE id = ?",
                (self._trip_id,),
            )
            self._conn.commit()

    def close_trip(self) -> str:
        """Đóng chuyến đi và xuất Excel. Trả về đường dẫn file."""
        if self._trip_id is None:
            return ""
        elapsed = (datetime.now() - self._trip_start).total_seconds()
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at = ?, duration_seconds = ? WHERE id = ?",
                (datetime.now().isoformat(), elapsed, self._trip_id),
            )
            self._conn.commit()
        path = self.export_trip(self._trip_id)
        self._trip_id = None
        return path

    def wipe_data(self):
        """Xóa toàn bộ dữ liệu và reset ID về 1."""
        with self._lock:
            self._conn.executescript("""
                DELETE FROM warnings;
                DELETE FROM sessions;
                DELETE FROM sqlite_sequence WHERE name='warnings';
                DELETE FROM sqlite_sequence WHERE name='sessions';
            """)

    # ─────────────────────────── QUERIES ───────────────────────────

    def fetch_all_trips(self) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def fetch_trip_alerts(self, trip_id: int) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM warnings WHERE session_id = ? ORDER BY timestamp",
                (trip_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def fetch_trip(self, trip_id: int) -> Optional[Dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (trip_id,)
            ).fetchone()
        return dict(row) if row else None

    # ─────────────────────────── EXPORT ───────────────────────────

    def trip_file_path(self, trip_id: int) -> Path:
        """Trả về đường dẫn file Excel dự kiến của chuyến đi."""
        trip = self.fetch_trip(trip_id)
        date_str = (trip["started_at"] or "")[:16].replace("T", "_").replace(":", "h")
        return DATA_DIR / f"chuyen_{date_str}_id{trip_id}.xlsx"

    def export_trip(self, trip_id: int) -> str:
        """Xuất chuyến đi ra file Excel. Trả về đường dẫn file."""
        trip  = self.fetch_trip(trip_id)
        alerts = self.fetch_trip_alerts(trip_id)

        out_file = self.trip_file_path(trip_id)

        try:
            import pandas as pd

            dur = int(trip.get("duration_seconds") or 0)
            summary = {
                "Thông tin": [
                    "Mã chuyến",
                    "Bắt đầu",
                    "Kết thúc",
                    "Thời gian chạy",
                    "Tổng cảnh báo",
                    "— Buồn ngủ",
                    "— Ngáp",
                    "— Che miệng",
                    "— Gục đầu",
                    "— Điện thoại",
                    "— Hút thuốc",
                ],
                "Giá trị": [
                    trip["id"],
                    (trip["started_at"] or "")[:19].replace("T", " "),
                    (trip["ended_at"] or "")[:19].replace("T", " "),
                    f"{dur // 60} phút {dur % 60} giây",
                    trip.get("total_warnings", 0),
                    trip.get("drowsy_count", 0),
                    trip.get("yawn_count", 0),
                    trip.get("hand_cover_count", 0),
                    trip.get("head_drop_count", 0),
                    trip.get("phone_count", 0),
                    trip.get("smoking_count", 0),
                ],
            }
            df_summary = pd.DataFrame(summary)

            if alerts:
                df_alerts = pd.DataFrame(alerts)[["timestamp", "warning_type", "severity"]]
                df_alerts.columns = ["Thời điểm", "Loại cảnh báo", "Mức độ"]
                df_alerts["Thời điểm"] = df_alerts["Thời điểm"].str[:19].str.replace("T", " ")
            else:
                df_alerts = pd.DataFrame(columns=["Thời điểm", "Loại cảnh báo", "Mức độ"])

            with pd.ExcelWriter(str(out_file), engine="openpyxl") as writer:
                df_summary.to_excel(writer, sheet_name="Tổng Quan", index=False)
                df_alerts.to_excel(writer, sheet_name="Chi Tiết Cảnh Báo", index=False)

                for sheet_name in writer.sheets:
                    ws = writer.sheets[sheet_name]
                    for col in ws.columns:
                        max_len = max((len(str(cell.value or "")) for cell in col), default=10)
                        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 50)

        except ImportError:
            out_file = out_file.with_suffix(".csv")
            with open(out_file, "w", encoding="utf-8-sig") as f:
                f.write("Thời điểm,Loại cảnh báo,Mức độ\n")
                for a in alerts:
                    ts = (a["timestamp"] or "")[:19].replace("T", " ")
                    f.write(f"{ts},{a['warning_type']},{a['severity']}\n")

        return str(out_file)
