import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple
from settings import AppSettings, FrameResult


class FramePainter:
    def __init__(self):
        for fp in ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf", "arial.ttf"):
            try:
                self.font_body  = ImageFont.truetype(fp, 22)
                self.font_head  = ImageFont.truetype(fp, 18)
                print(f"[FramePainter] Font: {fp}")
                break
            except Exception:
                self.font_body = self.font_head = None
        if self.font_body is None:
            self.font_body = self.font_head = ImageFont.load_default()

        self.CLR_GOOD = (0, 220, 0)
        self.CLR_INFO = (0, 220, 255)
        self.CLR_WARN = (255, 50, 50)

    def _draw_panel(self, draw, x, y, w, title, lines):
        row_h = 28
        h = 38 + len(lines) * row_h + 6
        draw.rectangle([x, y, x + w, y + h], fill=(15, 15, 20), outline=(55, 55, 75))
        draw.text((x + 8, y + 8), title, font=self.font_head, fill=(160, 160, 190))
        draw.line([(x, y + 32), (x + w, y + 32)], fill=(55, 55, 75))
        for i, (text, color) in enumerate(lines):
            draw.text((x + 8, y + 38 + i * row_h), text, font=self.font_body, fill=color)

    def _progress_bar(self, cur, thr) -> Tuple[str, Tuple[int, int, int]]:
        filled = min(cur, thr)
        bar = "█" * filled + "░" * (thr - filled)
        col = self.CLR_WARN if cur >= thr else self.CLR_INFO
        return f"[{bar} {cur}/{thr}]", col

    def render(self, frame, result: FrameResult, counts: dict, face_gone_alert: bool):
        h, w = frame.shape[:2]

        if AppSettings.SHOW_DEBUG:
            for bbox, label, conf in result.bbox_list:
                x1, y1, x2, y2 = map(int, bbox)
                col = (0, 255, 0) if label in ("awake", "TinhTao") else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            if result.mouth_center:
                pass

        img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)

        MARGIN, PANEL_W, PANEL_Y = 8, 380, 8

        # ---- TRẠNG THÁI ----
        status_lines = []
        if result.has_face:
            status_lines.append(("  Khuôn mặt: PHÁT HIỆN", self.CLR_GOOD))
        else:
            s, c = self._progress_bar(counts.get("face_loss", 0), AppSettings.FACE_GONE_STREAK)
            status_lines.append((f"  Khuôn mặt: MẤT! {s}", c))

        if result.eye_ratio is not None:
            s, c = self._progress_bar(counts.get("eye", 0), AppSettings.EYE_STREAK)
            if result.eye_ratio < AppSettings.EAR_CUTOFF:
                status_lines.append((f"  EAR: {result.eye_ratio:.3f} < {AppSettings.EAR_CUTOFF} → nhắm mắt {s}", c))
            else:
                status_lines.append((f"  EAR: {result.eye_ratio:.3f} ≥ {AppSettings.EAR_CUTOFF} → mở mắt", self.CLR_GOOD))

        if result.mouth_ratio is not None:
            s, c = self._progress_bar(counts.get("mouth", 0), AppSettings.MOUTH_STREAK)
            if result.mouth_ratio > AppSettings.MAR_CUTOFF:
                status_lines.append((f"  MAR: {result.mouth_ratio:.3f} > {AppSettings.MAR_CUTOFF} → há miệng {s}", c))
            else:
                status_lines.append((f"  MAR: {result.mouth_ratio:.3f} ≤ {AppSettings.MAR_CUTOFF} → bình thường", self.CLR_GOOD))

        s, c = self._progress_bar(counts.get("_hand_mouth", 0), AppSettings.HAND_MOUTH_STREAK)
        status_lines.append((f"  Tay che miệng: {'CÓ' if result.palm_at_mouth else 'không'} {s}", c))

        s, c = self._progress_bar(counts.get("_hand_eyes", 0), AppSettings.HAND_EYE_STREAK)
        status_lines.append((f"  Tay che mắt:   {'CÓ' if result.palm_at_eyes else 'không'} {s}", c))

        self._draw_panel(draw, MARGIN, PANEL_Y, PANEL_W, "  TRẠNG THÁI", status_lines)

        # ---- CẢNH BÁO ----
        warn_lines = []

        eye_cnt  = counts.get("eye", 0)
        drowsy_c = counts.get("drowsy", 0)
        s, c = self._progress_bar(
            max(eye_cnt, int(drowsy_c * AppSettings.EYE_STREAK / AppSettings.YOLO_STREAK)),
            AppSettings.EYE_STREAK)
        warn_lines.append((f"  👁 Buồn ngủ (EAR / YOLO) {s}", c))

        mouth_cnt = counts.get("mouth", 0)
        yawn_cnt  = counts.get("yawn", 0)
        s, c = self._progress_bar(
            max(mouth_cnt, int(yawn_cnt * AppSettings.MOUTH_STREAK / AppSettings.YOLO_STREAK)),
            AppSettings.MOUTH_STREAK)
        warn_lines.append((f"  👄 Ngáp (MAR / YOLO)     {s}", c))

        hm_cnt  = counts.get("_hand_mouth", 0)
        cov_cnt = max(counts.get(k, 0) for k in ("NgapCheMieng", "CheMieng", "yawn_covered"))
        s, c = self._progress_bar(
            max(hm_cnt, int(cov_cnt * AppSettings.HAND_MOUTH_STREAK / AppSettings.YOLO_STREAK)),
            AppSettings.HAND_MOUTH_STREAK)
        warn_lines.append((f"  ✋ Che miệng (tay/YOLO)   {s}", c))

        he_cnt = counts.get("_hand_eyes", 0)
        s, c = self._progress_bar(he_cnt, AppSettings.HAND_EYE_STREAK)
        warn_lines.append((f"  🙈 Che mắt (tay)          {s}", c))

        fl_cnt = counts.get("face_loss", 0)
        hd_cnt = max(counts.get(k, 0) for k in ("head drop", "CuiDau"))
        s, c = self._progress_bar(
            max(fl_cnt, int(hd_cnt * AppSettings.FACE_GONE_STREAK / AppSettings.YOLO_STREAK)),
            AppSettings.FACE_GONE_STREAK)
        warn_lines.append((f"  😵 Gục đầu / quay mặt    {s}", c))

        shown = set()
        for label, msg in AppSettings.LABEL_TO_ALERT.items():
            if label in AppSettings.SKIP_LABELS:
                continue
            s, c = self._progress_bar(counts.get(label, 0), AppSettings.YOLO_STREAK)
            if msg not in shown:
                warn_lines.append((f"  📱 {msg:<25}{s}", c))
                shown.add(msg)

        self._draw_panel(draw, w - PANEL_W - MARGIN, PANEL_Y, PANEL_W, "  CẢNH BÁO", warn_lines)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
