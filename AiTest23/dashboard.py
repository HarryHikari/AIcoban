import tkinter as tk
from tkinter import messagebox, filedialog
import cv2
import numpy as np
import threading
import time
import winsound
from PIL import Image, ImageTk, ImageDraw, ImageFont
import traceback
from typing import Dict, Optional

from settings import AppSettings, FrameResult
from analyzers import FaceTracker, HandRegionMonitor, YoloClassifier
from recorder import TripLogger
from history import TripArchiveView

# ─────────────── THEME CHÍNH (xanh dương nhạt) ───────────────
C_BG     = "#EFF6FF"
C_PANEL  = "#DBEAFE"
C_HEADER = "#1D4ED8"
C_BORDER = "#93C5FD"
C_LABEL  = "#374151"
C_GREEN  = "#16A34A"
C_YELLOW = "#D97706"
C_RED    = "#DC2626"
C_BLUE   = "#1D4ED8"
C_ORANGE = "#EA580C"

FONT = "Segoe UI"

THRESH_MAP: Dict[str, int] = {
    "drowsy":     AppSettings.EYE_STREAK,
    "yawn":       AppSettings.MOUTH_STREAK,
    "hand_cover": AppSettings.HAND_MOUTH_STREAK,
    "hand_eyes":  AppSettings.HAND_EYE_STREAK,
    "head_drop":  AppSettings.FACE_GONE_STREAK,
    "phone":      AppSettings.YOLO_STREAK,
    "smoking":    AppSettings.YOLO_STREAK,
}
LABEL_MAP = {
    "drowsy": "⚠ BUỒN NGỦ", "yawn": "⚠ NGÁP",
    "hand_cover": "⚠ CHE MIỆNG", "hand_eyes": "⚠ CHE MẮT",
    "head_drop": "⚠ GỤC ĐẦU",
    "phone": "⚠ ĐIỆN THOẠI", "smoking": "⚠ HÚT THUỐC",
}
SEV_MAP = {
    "drowsy": "CAO", "yawn": "TRUNG BÌNH", "hand_cover": "TRUNG BÌNH",
    "hand_eyes": "TRUNG BÌNH",
    "head_drop": "CAO", "phone": "CAO", "smoking": "CAO",
}
LOG_MAP = {
    "drowsy": "BUỒN NGỦ", "yawn": "NGÁP", "hand_cover": "CHE MIỆNG",
    "hand_eyes": "CHE MẮT",
    "head_drop": "GỤC ĐẦU", "phone": "ĐIỆN THOẠI", "smoking": "HÚT THUỐC",
}


class MonitorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Hệ Thống Phát Hiện Buồn Ngủ Và Mất Tập Trung Khi Lái Xe")
        self.root.configure(bg=C_BG)
        self.root.resizable(True, True)

        self.running               = False
        self.cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._blink_state          = False
        self._was_alerting: Dict[str, bool] = {}
        self._clip_path: Optional[str] = None
        self._last_beep: float     = 0.0

        self._cam_win:        Optional[tk.Toplevel] = None
        self._cam_lbl:        Optional[tk.Label]    = None
        self._cam_banner:     Optional[tk.Frame]    = None
        self._cam_banner_lbl: Optional[tk.Label]    = None

        self.face_tracker   = None
        self.hand_monitor   = None
        self.obj_classifier = None
        self.trip_log       = TripLogger()

        self._overlay_font = None
        for fp in ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf"):
            try:
                self._overlay_font = ImageFont.truetype(fp, 18)
                break
            except Exception:
                pass
        if self._overlay_font is None:
            self._overlay_font = ImageFont.load_default()

        self._alert_streak  = 0
        self._live_alerts: list = []

        self._setup_layout()
        self.root.bind("<q>", lambda _: self.halt())
        self.root.after(1200, self._blink_tick)

        self._models_ready = False
        threading.Thread(target=self._load_models_bg, daemon=True).start()

    # ══════════════════════ GIAO DIỆN CHÍNH ══════════════════════

    def _setup_layout(self):
        self._make_header()
        self._make_guide()
        self._make_toolbar()

    # ── Thanh tiêu đề ────────────────────────────────────────────
    def _make_header(self):
        bar = tk.Frame(self.root, bg=C_HEADER, height=68)
        bar.pack(fill=tk.X)
        bar.pack_propagate(False)

        tk.Label(
            bar,
            text="🚗   HỆ THỐNG PHÁT HIỆN BUỒN NGỦ VÀ MẤT TẬP TRUNG KHI LÁI XE",
            bg=C_HEADER, fg="white", font=(FONT, 17, "bold"),
        ).pack(side=tk.LEFT, padx=24, pady=18)

        self._lbl_status = tk.Label(
            bar, text="● DỪNG", bg=C_HEADER, fg="#93C5FD", font=(FONT, 13, "bold"),
        )
        self._lbl_status.pack(side=tk.RIGHT, padx=24)

    # ── Khu vực hướng dẫn 2 cột ──────────────────────────────────
    def _make_guide(self):
        outer = tk.Frame(self.root, bg=C_BG)
        outer.pack(fill=tk.BOTH, expand=True, padx=16, pady=(6, 0))

        hdr = tk.Frame(outer, bg=C_HEADER, height=42)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)
        tk.Label(hdr, text="📋   HƯỚNG DẪN SỬ DỤNG HỆ THỐNG",
                 bg=C_HEADER, fg="white", font=(FONT, 13, "bold")).pack(
            side=tk.LEFT, padx=14, pady=8)

        cols = tk.Frame(outer, bg=C_PANEL,
                        highlightbackground=C_BORDER, highlightthickness=1)
        cols.pack(fill=tk.BOTH, expand=True)

        left = tk.Frame(cols, bg=C_PANEL)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(20, 10), pady=14)
        tk.Frame(cols, bg=C_BORDER, width=1).pack(side=tk.LEFT, fill=tk.Y, pady=10)
        right = tk.Frame(cols, bg=C_PANEL)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 20), pady=14)

        self._fill_column(left, [
            ("⚙️  CHUẨN BỊ", [
                "①  Kết nối webcam với máy tính",
                "②  Ngồi trước camera, cách 50 – 80 cm",
                "③  Đảm bảo khu vực có đủ ánh sáng",
            ]),
            ("▶  BẮT ĐẦU GIÁM SÁT", [
                "④  Nhấn nút  ▶ BẮT ĐẦU  bên dưới",
                "⑤  Cửa sổ camera mở toàn màn hình tự động",
                "⑥  Giữ khuôn mặt trong khung hình camera",
            ]),
            ("⏹  KẾT THÚC", [
                "⑦  Nhấn  ■ DỪNG  hoặc phím  Q  để thoát",
                "⑧  Kết quả phiên được lưu tự động vào Excel",
                "⑨  Xem lại lịch sử qua nút  📋 LỊCH SỬ",
            ]),
        ])

        self._fill_column(right, [
            ("🔔  HỆ THỐNG PHÁT HIỆN", [
                "•   Buồn ngủ  (mắt nhắm lâu)",
                "•   Ngáp miệng",
                "•   Tay che miệng",
                "•   Gục đầu / quay mặt khỏi camera",
                "•   Sử dụng điện thoại khi lái xe",
                "•   Hút thuốc lá khi lái xe",
            ]),
            ("💡  LƯU Ý", [
                "•   Trạng thái phát hiện hiển thị trực tiếp",
                "     trên video  (góc trên bên trái)",
                "•   Cảnh báo xuất hiện ở đầu cửa sổ camera",
                "•   Âm thanh cảnh báo khi phát hiện",
                "     hành vi nguy hiểm vượt ngưỡng",
                "•   Sau 4 lần bíp liên tiếp, lần thứ 5 sẽ phát",
                "     1 tiếng bíp to dài 4 giây để đánh thức",
                "•   Phân tích video ghi sẵn qua  📁 NHẬP VIDEO",
            ]),
        ])

    def _fill_column(self, parent, sections):
        for title, items in sections:
            tk.Label(parent, text=title, bg=C_PANEL, fg=C_BLUE,
                     font=(FONT, 13, "bold"), anchor="w").pack(fill=tk.X, pady=(12, 3))
            tk.Frame(parent, bg=C_BORDER, height=1).pack(fill=tk.X, pady=(0, 6))
            for item in items:
                tk.Label(parent, text=f"   {item}", bg=C_PANEL, fg=C_LABEL,
                         font=(FONT, 12), anchor="w", justify=tk.LEFT).pack(fill=tk.X, pady=2)

    # ── Thanh điều khiển ─────────────────────────────────────────
    def _make_toolbar(self):
        bar = tk.Frame(self.root, bg=C_PANEL, height=72)
        bar.pack(fill=tk.X, padx=16, pady=12)
        bar.pack_propagate(False)

        self._btn_begin = tk.Button(
            bar, text="▶   ĐANG TẢI MODEL...", command=lambda: self.begin(use_cam=True),
            bg=C_GREEN, fg="white", font=(FONT, 13, "bold"),
            relief=tk.FLAT, padx=26, pady=8, cursor="hand2",
            activebackground="#15803D", activeforeground="white",
            state=tk.DISABLED,
        )
        self._btn_begin.pack(side=tk.LEFT, padx=14, pady=12)

        self._btn_halt = tk.Button(
            bar, text="■   DỪNG", command=self.halt,
            bg=C_RED, fg="white", font=(FONT, 13, "bold"),
            relief=tk.FLAT, padx=26, pady=8, cursor="hand2",
            activebackground="#B91C1C", activeforeground="white",
            state=tk.DISABLED,
        )
        self._btn_halt.pack(side=tk.LEFT, padx=6, pady=12)

        tk.Button(
            bar, text="📋   LỊCH SỬ", command=self._show_history,
            bg=C_HEADER, fg="white", font=(FONT, 13, "bold"),
            relief=tk.FLAT, padx=22, pady=8, cursor="hand2",
            activebackground="#1E40AF", activeforeground="white",
        ).pack(side=tk.LEFT, padx=14, pady=12)

        tk.Button(
            bar, text="📁   NHẬP VIDEO", command=self._pick_video,
            bg="#7C3AED", fg="white", font=(FONT, 13, "bold"),
            relief=tk.FLAT, padx=22, pady=8, cursor="hand2",
            activebackground="#6D28D9", activeforeground="white",
        ).pack(side=tk.LEFT, padx=6, pady=12)

        self._clip_lbl = tk.Label(bar, text="", bg=C_PANEL, fg=C_BLUE, font=(FONT, 11))
        self._clip_lbl.pack(side=tk.LEFT, padx=8)

        self._save_lbl = tk.Label(bar, text="", bg=C_PANEL, fg=C_GREEN, font=(FONT, 10))
        self._save_lbl.pack(side=tk.LEFT, padx=4)

        tk.Label(bar, text="Nhấn 'q' để dừng nhanh.",
                 bg=C_PANEL, fg=C_LABEL, font=(FONT, 12)).pack(side=tk.RIGHT, padx=18)

    # ══════════════════════ CỬA SỔ WEBCAM FULL ══════════════════════

    def _launch_cam_view(self):
        self._cam_win = tk.Toplevel(self.root)
        self._cam_win.title("📷  Camera – Đang Giám Sát")
        self._cam_win.configure(bg="black")
        self._cam_win.resizable(True, True)
        self._cam_win.protocol("WM_DELETE_WINDOW", self.halt)

        self._cam_banner = tk.Frame(self._cam_win, bg="black", height=40)
        self._cam_banner.pack(fill=tk.X)
        self._cam_banner.pack_propagate(False)
        self._cam_banner_lbl = tk.Label(
            self._cam_banner, text="",
            bg="black", fg="#FCA5A5",
            font=(FONT, 13, "bold"),
        )
        self._cam_banner_lbl.pack(expand=True)

        self._cam_lbl = tk.Label(self._cam_win, bg="black")
        self._cam_lbl.pack(fill=tk.BOTH, expand=True)

        self._cam_win.state("zoomed")

    def _destroy_cam_view(self):
        if self._cam_win and self._cam_win.winfo_exists():
            self._cam_win.destroy()
        self._cam_win        = None
        self._cam_lbl        = None
        self._cam_banner     = None
        self._cam_banner_lbl = None

    # ══════════════════════ OVERLAY TRÊN VIDEO ══════════════════════

    def _stamp_overlay(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Vẽ 3 dòng trạng thái lên góc trái trên video (blend nhẹ vào nền)."""
        rows = []

        if result.has_face:
            rows.append(("Khuôn mặt:  PHÁT HIỆN ✓", (74, 222, 128)))
        else:
            rows.append(("Khuôn mặt:  MẤT!", (248, 113, 113)))

        if result.eye_ratio is not None:
            st  = "Nhắm" if result.eyes_shut else "Mở"
            col = (248, 113, 113) if result.eyes_shut else (74, 222, 128)
            rows.append((f"EAR (Mắt):  {result.eye_ratio:.3f}  ({st})", col))
        else:
            rows.append(("EAR (Mắt):  —", (100, 116, 139)))

        if result.mouth_ratio is not None:
            wide = result.mouth_ratio > AppSettings.MAR_CUTOFF
            col  = (252, 211, 77) if wide else (74, 222, 128)
            st   = "Há miệng" if wide else "Bình thường"
            rows.append((f"MAR (Miệng):  {result.mouth_ratio:.3f}  ({st})", col))
        else:
            rows.append(("MAR (Miệng):  —", (100, 116, 139)))

        alerts = self._live_alerts
        if alerts:
            names   = [a.replace("⚠ ", "").strip() for a in alerts]
            st_text = "Trạng thái:  ⚠ " + "  |  ".join(names)
            rows.append((st_text, (248, 113, 113)))
        else:
            rows.append(("Trạng thái:  Bình thường ✓", (74, 222, 128)))

        pad, lh, bw = 12, 28, 420
        bh = pad * 2 + len(rows) * lh
        x1, y1 = 14, 14
        x2, y2 = x1 + bw, y1 + bh
        hf, wf = frame.shape[:2]
        x2c, y2c = min(x2, wf), min(y2, hf)

        roi = frame[y1:y2c, x1:x2c].astype(np.float32)
        frame[y1:y2c, x1:x2c] = (
            roi * 0.25 + np.array([15, 23, 42], dtype=np.float32) * 0.75
        ).clip(0, 255).astype(np.uint8)

        img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for i, (text, color) in enumerate(rows):
            draw.text((x1 + pad, y1 + pad + i * lh),
                      text, font=self._overlay_font, fill=color)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # ══════════════════════ FLASH ══════════════════════

    def _blink_tick(self):
        self._blink_state = not self._blink_state
        delay = 1200 if self._blink_state else 350
        self.root.after(delay, self._blink_tick)

    def _trigger_loud_beep(self):
        """Cảnh báo lớn – 1 tiếng bíp dài 4 giây ở tần số chói tai nhất (~3200 Hz)."""
        try:
            winsound.Beep(3200, 4000)
        except Exception:
            pass

    # ══════════════════════ CẬP NHẬT UI ══════════════════════

    def _refresh_alerts(self, counts: Dict):
        """Kiểm tra ngưỡng, cập nhật banner webcam, beep, runstate."""
        if not self.running:
            return

        def _pick(*keys): return max(counts.get(k, 0) for k in keys)
        def _scale(v, fr, to): return int(v * to / fr) if fr else 0

        bar_vals = {
            "drowsy":     max(counts.get("eye", 0),
                              _scale(_pick("drowsy", "BuonNgu"),
                                     AppSettings.YOLO_STREAK, AppSettings.EYE_STREAK)),
            "yawn":       max(counts.get("mouth", 0),
                              _scale(_pick("yawn", "Ngap"),
                                     AppSettings.YOLO_STREAK, AppSettings.MOUTH_STREAK)),
            "hand_cover": max(counts.get("_hand_mouth", 0),
                              _scale(_pick("NgapCheMieng", "CheMieng", "yawn_covered"),
                                     AppSettings.YOLO_STREAK, AppSettings.HAND_MOUTH_STREAK)),
            "hand_eyes":  counts.get("_hand_eyes", 0),
            "head_drop":  max(counts.get("face_loss", 0),
                              _scale(_pick("head drop", "CuiDau"),
                                     AppSettings.YOLO_STREAK, AppSettings.FACE_GONE_STREAK)),
            "phone":      _pick("phone", "DienThoai", "NgheDienThoai"),
            "smoking":    _pick("smoking", "HutThuoc", "ThuocLa"),
        }

        active = []
        for key, max_val in THRESH_MAP.items():
            cur   = bar_vals.get(key, 0)
            ratio = min(cur / max_val, 1.0) if max_val else 0.0
            if ratio >= 1.0:
                active.append(LABEL_MAP[key])
                if not self._was_alerting.get(key, False):
                    self.trip_log.record_alert(LOG_MAP[key], SEV_MAP[key])
            self._was_alerting[key] = (ratio >= 1.0)

        self._live_alerts = active

        if active:
            now = time.time()
            if now - self._last_beep >= 3.0:
                self._last_beep = now
                self._alert_streak += 1
                if self._alert_streak >= 5:
                    threading.Thread(target=self._trigger_loud_beep, daemon=True).start()
                else:
                    threading.Thread(
                        target=lambda: winsound.Beep(2000, 900), daemon=True).start()
        else:
            self._alert_streak = 0

        if self._cam_banner and self._cam_banner.winfo_exists():
            if active and self._blink_state:
                self._cam_banner.config(bg="#7F1D1D")
                self._cam_banner_lbl.config(
                    text="     |     ".join(active),
                    bg="#7F1D1D", fg="#FCA5A5",
                )
            else:
                self._cam_banner.config(bg="black")
                self._cam_banner_lbl.config(text="", bg="black")

        if active:
            self._lbl_status.config(
                text="● CẢNH BÁO!", fg=C_RED if self._blink_state else C_ORANGE)
        else:
            self._lbl_status.config(text="● ĐANG CHẠY", fg="#86EFAC")

    def _render_frame(self, frame: np.ndarray, result: FrameResult):
        """Scale frame trước, sau đó vẽ overlay lên frame đã scale → chữ cố định 18px."""
        if not self.running or self._cam_lbl is None:
            return
        if self._cam_win is None or not self._cam_win.winfo_exists():
            return

        lbl_w = self._cam_lbl.winfo_width()
        lbl_h = self._cam_lbl.winfo_height()
        h, w  = frame.shape[:2]

        if lbl_w > 1 and lbl_h > 1:
            scale  = min(lbl_w / w, lbl_h / h)
            nw, nh = int(w * scale), int(h * scale)
        else:
            nw, nh = w, h

        small     = cv2.resize(frame, (nw, nh))
        annotated = self._stamp_overlay(small, result)
        rgb       = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        photo     = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._cam_lbl.config(image=photo)
        self._cam_lbl._photo = photo

    # ══════════════════════ LUỒNG PHÁT HIỆN ══════════════════════

    def _load_models_bg(self):
        try:
            self.root.after(0, lambda: self._btn_begin.config(
                text="▶   ĐANG TẢI MODEL...", state=tk.DISABLED))
            self.face_tracker   = FaceTracker()
            self.hand_monitor   = HandRegionMonitor()
            self.obj_classifier = YoloClassifier()
            self._models_ready  = True
            self.root.after(0, lambda: self._btn_begin.config(
                text="▶   BẮT ĐẦU", state=tk.NORMAL))
        except Exception:
            traceback.print_exc()

    def _analysis_loop(self):
        try:
            while not self._models_ready:
                time.sleep(0.1)

            src = self._clip_path
            self.cap = (cv2.VideoCapture(src) if src
                        else cv2.VideoCapture(0, cv2.CAP_DSHOW))

            if not self.cap.isOpened():
                msg = "Không mở được video!" if src else "Không mở được camera!"
                self.root.after(0, lambda m=msg: (
                    messagebox.showerror("Lỗi", m), self.halt()))
                return

            if not src:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  AppSettings.CAM_W)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, AppSettings.CAM_H)

            vid_fps     = self.cap.get(cv2.CAP_PROP_FPS) if src else 0
            frame_delay = (1.0 / vid_fps) if vid_fps and vid_fps > 0 else 0
            counts: Dict[str, int] = {}
            t_prev = time.time()

            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    if src:
                        self.root.after(0, lambda: messagebox.showinfo(
                            "Xong", "Đã phân tích xong video."))
                        self.root.after(0, self.halt)
                    break

                result = self._run_detectors(frame)
                self._bump_counts(result, counts)

                if AppSettings.SHOW_DEBUG:
                    for bbox, lbl, conf in result.bbox_list:
                        x1, y1, x2, y2 = map(int, bbox)
                        c = (0, 255, 0) if lbl in ("awake", "TinhTao") else (0, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
                        cv2.putText(frame, f"{lbl} {conf:.2f}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

                sc = dict(counts)
                sr = result
                sf = frame.copy()

                self.root.after(0, lambda c=sc: self._refresh_alerts(c))
                self.root.after(0, lambda fr=sf, r=sr: self._render_frame(fr, r))

                if frame_delay:
                    elapsed = time.time() - t_prev
                    wait    = frame_delay - elapsed
                    if wait > 0:
                        time.sleep(wait)
                    t_prev = time.time()

        except Exception:
            traceback.print_exc()
        finally:
            if self.cap:
                self.cap.release()

    def _run_detectors(self, frame) -> FrameResult:
        res = FrameResult()
        h, w = frame.shape[:2]
        res.found_labels, res.bbox_list = self.obj_classifier.run(frame)
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        landmarks = self.face_tracker.run(rgb)
        mouth_pos, l_eye_pos, r_eye_pos, face_w = None, None, None, 0.25
        if landmarks:
            res.has_face    = True
            res.eye_ratio   = (
                self.face_tracker.compute_ear(landmarks, AppSettings.L_EYE_IDX)
                + self.face_tracker.compute_ear(landmarks, AppSettings.R_EYE_IDX)
            ) / 2.0
            res.mouth_ratio  = self.face_tracker.compute_mar(landmarks)
            res.eyes_shut    = res.eye_ratio   < AppSettings.EAR_CUTOFF
            res.mouth_wide   = res.mouth_ratio > AppSettings.MAR_CUTOFF
            mx = (landmarks[AppSettings.MOUTH_L_PT].x + landmarks[AppSettings.MOUTH_R_PT].x) / 2.0
            my = (landmarks[AppSettings.MOUTH_TOP_PT].y + landmarks[AppSettings.MOUTH_BOT_PT].y) / 2.0
            mouth_pos        = (mx, my)
            res.mouth_center = (int(mx * w), int(my * h))
            face_w           = abs(landmarks[AppSettings.MOUTH_R_PT].x
                                   - landmarks[AppSettings.MOUTH_L_PT].x) * 2.0
            l_eye_pos = (
                (landmarks[AppSettings.L_EYE_IDX[0]].x + landmarks[AppSettings.L_EYE_IDX[3]].x) / 2.0,
                (landmarks[AppSettings.L_EYE_IDX[0]].y + landmarks[AppSettings.L_EYE_IDX[3]].y) / 2.0,
            )
            r_eye_pos = (
                (landmarks[AppSettings.R_EYE_IDX[0]].x + landmarks[AppSettings.R_EYE_IDX[3]].x) / 2.0,
                (landmarks[AppSettings.R_EYE_IDX[0]].y + landmarks[AppSettings.R_EYE_IDX[3]].y) / 2.0,
            )
            if AppSettings.YAWN_SET.intersection(res.found_labels):
                res.mouth_wide = False
        res.palm_at_mouth, res.palm_at_eyes = self.hand_monitor.run(
            rgb, mouth_pos, l_eye_pos, r_eye_pos, face_w)
        return res

    _TOLERANCE = 4

    def _bump_counts(self, result: FrameResult, counts: Dict):
        if result.has_face:
            counts["eye"]         = counts.get("eye",   0) + 1 if result.eyes_shut  else 0
            counts["mouth"]       = counts.get("mouth", 0) + 1 if result.mouth_wide  else 0
            counts["face_loss"]   = 0
            counts["_eye_miss"]   = 0
            counts["_mouth_miss"] = 0
        else:
            counts["_eye_miss"]   = counts.get("_eye_miss",   0) + 1
            counts["_mouth_miss"] = counts.get("_mouth_miss", 0) + 1
            if counts["_eye_miss"]   > self._TOLERANCE: counts["eye"]   = 0
            if counts["_mouth_miss"] > self._TOLERANCE: counts["mouth"] = 0
            counts["face_loss"]   = counts.get("face_loss", 0) + 1

        counts["_hand_mouth"] = (
            counts.get("_hand_mouth", 0) + 1 if result.palm_at_mouth else 0)
        counts["_hand_eyes"] = (
            counts.get("_hand_eyes", 0) + 1 if result.palm_at_eyes else 0)

        for label in result.found_labels:
            counts[label] = counts.get(label, 0) + 1
            counts[f"_miss_{label}"] = 0

        active   = set(result.found_labels)
        _intern  = {"eye", "mouth", "face_loss", "_hand_mouth", "_eye_miss", "_mouth_miss"}
        for label in list(counts):
            if label.startswith("_miss_") or label in _intern:
                continue
            if label not in active:
                mk = f"_miss_{label}"
                counts[mk] = counts.get(mk, 0) + 1
                if counts[mk] > self._TOLERANCE:
                    counts[label] = 0

    # ══════════════════════ ĐIỀU KHIỂN ══════════════════════

    def begin(self, use_cam: bool = False):
        if self.running:
            return
        if use_cam:
            self._clip_path = None
            self._clip_lbl.config(text="")
        self.running = True
        self._was_alerting.clear()
        self._save_lbl.config(text="")
        self._btn_begin.config(state=tk.DISABLED)
        self._btn_halt.config(state=tk.NORMAL)
        self._lbl_status.config(text="● ĐANG CHẠY", fg="#86EFAC")

        self._launch_cam_view()

        self.trip_log.begin_trip()
        self._thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self._thread.start()

    def halt(self):
        self.running = False
        self._alert_streak = 0
        self._btn_begin.config(state=tk.NORMAL)
        self._btn_halt.config(state=tk.DISABLED)
        self._lbl_status.config(text="● DỪNG", fg="#93C5FD")
        self._destroy_cam_view()
        threading.Thread(target=self._save_trip, daemon=True).start()

    def _save_trip(self):
        path = self.trip_log.close_trip()
        if path:
            self.root.after(0, lambda p=path: self._save_lbl.config(
                text=f"✓ Đã lưu: {p}", fg=C_GREEN))

    def _pick_video(self):
        path = filedialog.askopenfilename(
            title="Chọn file video để phân tích",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.ts"),
                       ("Tất cả", "*.*")],
        )
        if not path:
            return
        self._clip_path = path
        short = path.split("/")[-1].split("\\")[-1]
        self._clip_lbl.config(text=f"🎬 {short}")
        if self.running:
            self.halt()
        self.root.after(300, self.begin)

    def _show_history(self):
        TripArchiveView(self.root, self.trip_log)

    def handle_exit(self):
        self.running = False
        self._destroy_cam_view()
        threading.Thread(target=self.trip_log.close_trip, daemon=True).start()
        self.root.destroy()


# ══════════════════════════════ ENTRY POINT ══════════════════════════════

def main():
    root = tk.Tk()
    app  = MonitorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.handle_exit)

    root.minsize(1200, 480)

    root.update_idletasks()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    rw = max(root.winfo_width(), 1200)
    rh = root.winfo_height()
    root.geometry(f"{rw}x{rh}+{(sw - rw) // 2}+{(sh - rh) // 2}")

    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
