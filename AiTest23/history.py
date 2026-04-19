"""
lichsu.py — Cửa sổ xem lại lịch sử chuyến đi.
"""

import tkinter as tk
from tkinter import messagebox, ttk
import threading

from recorder import TripLogger

# ── Theme (giữ nhất quán với gui.py) ──────────────────────────────────────
C_BG     = "#0D1117"
C_PANEL  = "#161B22"
C_HEADER = "#010409"
C_BORDER = "#30363D"
C_TEXT   = "#E6EDF3"
C_LABEL  = "#C9D1D9"
C_DIM    = "#8B949E"
C_GREEN  = "#3FB950"
C_YELLOW = "#D29922"
C_RED    = "#F85149"
C_BLUE   = "#58A6FF"
FONT     = "Segoe UI"


class TripArchiveView(tk.Toplevel):
    """Cửa sổ xem lại lịch sử chuyến đi."""

    def __init__(self, parent: tk.Tk, logger: TripLogger):
        super().__init__(parent)
        self.title("Lịch Sử Chuyến Đi")
        self.configure(bg=C_BG)
        self.geometry("1000x620")
        self.resizable(True, True)
        self.logger = logger
        self._apply_tree_style()
        self._build_layout()
        self._populate_trips()

    # ── Style ─────────────────────────────────────────────────────────────
    def _apply_tree_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("H.Treeview",
            background=C_PANEL, foreground=C_TEXT, fieldbackground=C_PANEL,
            rowheight=34, font=(FONT, 11),
        )
        s.configure("H.Treeview.Heading",
            background=C_HEADER, foreground=C_LABEL, font=(FONT, 11, "bold"),
            relief="flat",
        )
        s.map("H.Treeview",
            background=[("selected", "#1F6FEB")],
            foreground=[("selected", "white")],
        )

    # ── Build UI ──────────────────────────────────────────────────────────
    def _build_layout(self):
        bar = tk.Frame(self, bg=C_HEADER, height=48)
        bar.pack(fill=tk.X)
        bar.pack_propagate(False)
        tk.Label(bar, text="📋   LỊCH SỬ CHUYẾN ĐI", bg=C_HEADER, fg=C_BLUE,
                 font=(FONT, 13, "bold")).pack(side=tk.LEFT, padx=16, pady=12)

        content = tk.Frame(self, bg=C_BG)
        content.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ── Left: danh sách chuyến ──────────────────────────────────────
        left_wrap = tk.Frame(content, bg=C_PANEL,
                             highlightbackground=C_BORDER, highlightthickness=1)
        left_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        tk.Label(left_wrap, text="Danh sách chuyến đi", bg=C_HEADER, fg=C_LABEL,
                 font=(FONT, 11, "bold")).pack(fill=tk.X, ipadx=8, ipady=5)

        trip_cols = ("id", "date", "duration", "total")
        self._trip_tree = ttk.Treeview(
            left_wrap, columns=trip_cols, show="headings",
            style="H.Treeview", selectmode="browse",
        )
        col_cfg = {"id": ("#", 40), "date": ("Ngày & Giờ", 160),
                   "duration": ("Thời gian", 100), "total": ("Tổng cảnh báo", 110)}
        for col, (text, w) in col_cfg.items():
            self._trip_tree.heading(col, text=text)
            self._trip_tree.column(col, width=w, anchor="center")

        sb1 = ttk.Scrollbar(left_wrap, orient=tk.VERTICAL, command=self._trip_tree.yview)
        self._trip_tree.configure(yscrollcommand=sb1.set)
        self._trip_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=8)
        sb1.pack(side=tk.LEFT, fill=tk.Y, pady=8, padx=(0, 4))
        self._trip_tree.bind("<<TreeviewSelect>>", self._on_trip_selected)

        # ── Right: chi tiết cảnh báo ────────────────────────────────────
        right_wrap = tk.Frame(content, bg=C_PANEL,
                              highlightbackground=C_BORDER, highlightthickness=1)
        right_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._detail_lbl = tk.Label(
            right_wrap, text="Chi tiết cảnh báo",
            bg=C_HEADER, fg=C_LABEL, font=(FONT, 11, "bold"),
        )
        self._detail_lbl.pack(fill=tk.X, ipadx=8, ipady=5)

        alert_cols = ("time", "type", "severity")
        self._alert_tree = ttk.Treeview(
            right_wrap, columns=alert_cols, show="headings",
            style="H.Treeview", selectmode="browse",
        )
        alert_cfg = {"time": ("Thời điểm", 170), "type": ("Loại cảnh báo", 170),
                     "severity": ("Mức độ", 90)}
        for col, (text, w) in alert_cfg.items():
            self._alert_tree.heading(col, text=text)
            self._alert_tree.column(col, width=w, anchor="center")

        sb2 = ttk.Scrollbar(right_wrap, orient=tk.VERTICAL, command=self._alert_tree.yview)
        self._alert_tree.configure(yscrollcommand=sb2.set)
        self._alert_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=8)
        sb2.pack(side=tk.LEFT, fill=tk.Y, pady=8, padx=(0, 4))

        # ── Bottom buttons ───────────────────────────────────────────────
        btn_bar = tk.Frame(self, bg=C_PANEL, height=52)
        btn_bar.pack(fill=tk.X, padx=10, pady=(0, 10))
        btn_bar.pack_propagate(False)

        tk.Button(
            btn_bar, text="📊   Xuất Excel chuyến này", command=self._do_export,
            bg=C_GREEN, fg="white", font=(FONT, 10, "bold"),
            relief=tk.FLAT, padx=16, pady=5, cursor="hand2",
        ).pack(side=tk.LEFT, padx=4, pady=10)

        tk.Button(
            btn_bar, text="🗑   Xóa tất cả", command=self._do_clear,
            bg="#6E2020", fg="white", font=(FONT, 10, "bold"),
            relief=tk.FLAT, padx=16, pady=5, cursor="hand2",
            activebackground="#8B0000", activeforeground="white",
        ).pack(side=tk.LEFT, padx=4, pady=10)

        self._status_lbl = tk.Label(btn_bar, text="", bg=C_PANEL, fg=C_GREEN, font=(FONT, 11))
        self._status_lbl.pack(side=tk.LEFT, padx=12)

    # ── Data loading ──────────────────────────────────────────────────────
    def _populate_trips(self):
        for item in self._trip_tree.get_children():
            self._trip_tree.delete(item)

        trips = self.logger.fetch_all_trips()
        for t in trips:
            dur = int(t.get("duration_seconds") or 0)
            dur_str  = f"{dur // 60}p {dur % 60:02d}s"
            date_str = (t["started_at"] or "")[:16].replace("T", "  ")
            self._trip_tree.insert("", tk.END, iid=str(t["id"]), values=(
                t["id"], date_str, dur_str, t.get("total_warnings", 0),
            ))

        self._status_lbl.config(text=f"Tổng {len(trips)} chuyến đi", fg=C_DIM)

    def _on_trip_selected(self, _event):
        sel = self._trip_tree.selection()
        if not sel:
            return
        trip_id = int(sel[0])
        trip = self.logger.fetch_trip(trip_id)
        if trip:
            date_str = (trip["started_at"] or "")[:16].replace("T", " ")
            self._detail_lbl.config(
                text=f"Chi tiết cảnh báo — Chuyến #{trip_id}  ({date_str})"
            )

        for item in self._alert_tree.get_children():
            self._alert_tree.delete(item)

        alerts = self.logger.fetch_trip_alerts(trip_id)
        for a in alerts:
            ts  = (a["timestamp"] or "")[:19].replace("T", " ")
            sev = a.get("severity", "")
            tag = "high" if sev == "CAO" else "mid"
            self._alert_tree.insert("", tk.END, values=(ts, a["warning_type"], sev), tags=(tag,))

        self._alert_tree.tag_configure("high", foreground="#F85149")
        self._alert_tree.tag_configure("mid",  foreground="#D29922")

    # ── Export ────────────────────────────────────────────────────────────
    def _do_export(self):
        sel = self._trip_tree.selection()
        if not sel:
            self._status_lbl.config(text="Chọn một chuyến đi trước!", fg=C_YELLOW)
            return
        trip_id = int(sel[0])

        expected = self.logger.trip_file_path(trip_id)
        found = next(
            (p for p in (expected, expected.with_suffix(".csv")) if p.exists()),
            None,
        )
        if found:
            self._status_lbl.config(
                text=f"⚠ File đã có rồi ({found.name}), hãy kiểm tra trong thư mục:  {found.parent.resolve()}",
                fg=C_YELLOW,
            )
            return

        self._status_lbl.config(text="Đang xuất...", fg=C_DIM)
        self.update_idletasks()

        def do_export():
            path = self.logger.export_trip(trip_id)
            self.after(0, lambda p=path: self._status_lbl.config(
                text=f"✓ Đã xuất: {p}", fg=C_GREEN
            ))

        threading.Thread(target=do_export, daemon=True).start()

    def _do_clear(self):
        ok = messagebox.askyesno(
            "Xác nhận xóa",
            "Xóa TOÀN BỘ lịch sử chuyến đi và đặt lại ID về 1?\n\nHành động này không thể hoàn tác.",
            icon="warning",
            parent=self,
        )
        if not ok:
            return
        self.logger.wipe_data()
        for item in self._trip_tree.get_children():
            self._trip_tree.delete(item)
        for item in self._alert_tree.get_children():
            self._alert_tree.delete(item)
        self._detail_lbl.config(text="Chi tiết cảnh báo")
        self._status_lbl.config(text="✓ Đã xóa toàn bộ. ID sẽ bắt đầu từ 1.", fg=C_GREEN)
