import mediapipe as mp
import numpy as np
from scipy.spatial import distance
from pathlib import Path
import time
import urllib.request
from ultralytics import YOLO
from typing import List, Tuple, Optional
from settings import AppSettings

FRAME_RATE = 30


class FaceTracker:
    def __init__(self):
        self._runner = self._init_model()

    def _init_model(self):
        task_file = Path(__file__).parent / "face_landmarker.task"
        if not task_file.exists():
            print(f"Đang tải model MediaPipe từ {AppSettings.FACE_TASK_URL}...")
            urllib.request.urlretrieve(AppSettings.FACE_TASK_URL, task_file)

        from mediapipe.tasks.python import vision
        from mediapipe.tasks import python as mp_python

        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        landmarker = vision.FaceLandmarker.create_from_options(opts)

        def run(rgb):
            ts = int(time.time() * 1000)
            out = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
            )
            return out.face_landmarks[0] if out.face_landmarks else None

        return run

    def run(self, rgb_frame):
        return self._runner(rgb_frame)

    @staticmethod
    def compute_ear(landmarks, eye_pts):
        pts = [np.array([landmarks[i].x, landmarks[i].y]) for i in eye_pts]
        v1 = distance.euclidean(pts[1], pts[5])
        v2 = distance.euclidean(pts[2], pts[4])
        h  = distance.euclidean(pts[0], pts[3])
        return (v1 + v2) / (2.0 * h) if h != 0 else 0.0

    @staticmethod
    def compute_mar(landmarks):
        top   = np.array([landmarks[AppSettings.MOUTH_TOP_PT].x, landmarks[AppSettings.MOUTH_TOP_PT].y])
        bot   = np.array([landmarks[AppSettings.MOUTH_BOT_PT].x, landmarks[AppSettings.MOUTH_BOT_PT].y])
        left  = np.array([landmarks[AppSettings.MOUTH_L_PT].x,   landmarks[AppSettings.MOUTH_L_PT].y])
        right = np.array([landmarks[AppSettings.MOUTH_R_PT].x,   landmarks[AppSettings.MOUTH_R_PT].y])
        vert  = distance.euclidean(top, bot)
        horiz = distance.euclidean(left, right)
        return vert / horiz if horiz != 0 else 0.0


class HandRegionMonitor:
    HAND_TASK_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    TIP_IDS  = [4, 8, 12, 16, 20]
    ALL_IDS  = list(range(21))

    def __init__(self):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks import python as mp_python

        task_file = Path(__file__).parent / "hand_landmarker.task"
        if not task_file.exists():
            print("Đang tải model Hand Landmarker...")
            urllib.request.urlretrieve(self.HAND_TASK_URL, task_file)

        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)

    def run(
        self,
        rgb_frame,
        mouth_norm: Optional[Tuple[float, float]],
        left_eye_norm: Optional[Tuple[float, float]],
        right_eye_norm: Optional[Tuple[float, float]],
        face_width: float,
    ) -> Tuple[bool, bool]:
        """Trả về (palm_at_mouth, palm_at_eyes) — chỉ gọi model 1 lần/frame."""
        ts = int(time.time() * 1000)
        out = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame), ts
        )
        if not out.hand_landmarks:
            print("[DEBUG hand] Không phát hiện tay")
            return False, False

        mouth_radius = face_width * 0.7
        eye_radius   = face_width * 0.7
        print(f"[DEBUG hand] Phát hiện {len(out.hand_landmarks)} tay | face_w={face_width:.3f} | eye_r={eye_radius:.3f}"
              f" | L_eye={left_eye_norm} | R_eye={right_eye_norm}")

        at_mouth = False
        at_eyes  = False

        for hi, hand_pts in enumerate(out.hand_landmarks):
            wrist = hand_pts[0]
            mid9  = hand_pts[9]
            print(f"[DEBUG hand {hi}] wrist=({wrist.x:.3f},{wrist.y:.3f}) "
                  f"mcp9=({mid9.x:.3f},{mid9.y:.3f})")

            if mouth_norm and not at_mouth:
                mx, my = mouth_norm
                for tip_id in self.TIP_IDS:
                    pt = hand_pts[tip_id]
                    if ((pt.x - mx) ** 2 + (pt.y - my) ** 2) ** 0.5 < mouth_radius:
                        at_mouth = True
                        break

            if not at_eyes:
                min_l = min_r = 999.0
                for pid in self.ALL_IDS:
                    pt = hand_pts[pid]
                    if left_eye_norm:
                        lx, ly = left_eye_norm
                        d = ((pt.x - lx) ** 2 + (pt.y - ly) ** 2) ** 0.5
                        if d < min_l:
                            min_l = d
                        if d < eye_radius:
                            at_eyes = True
                            break
                    if right_eye_norm and not at_eyes:
                        rx, ry = right_eye_norm
                        d = ((pt.x - rx) ** 2 + (pt.y - ry) ** 2) ** 0.5
                        if d < min_r:
                            min_r = d
                        if d < eye_radius:
                            at_eyes = True
                            break
                print(f"[DEBUG hand {hi}] min_dist L={min_l:.3f} R={min_r:.3f} eye_r={eye_radius:.3f} → at_eyes={at_eyes}")

        return at_mouth, at_eyes


class YoloClassifier:
    def __init__(self, weights_path=AppSettings.YOLO_WEIGHTS):
        print(f"Đang tải YOLO model: {weights_path}")
        self.model = YOLO(weights_path)
        print(f"Các nhãn: {list(self.model.names.values())}")

    def run(self, frame) -> Tuple[List[str], List[Tuple]]:
        base_conf = min(AppSettings.MIN_CONFIDENCE.values())
        results = self.model(frame, verbose=False, conf=base_conf)

        targets = set(AppSettings.LABEL_TO_ALERT) | {"awake", "TinhTao"}
        labels, boxes = [], []

        for r in results:
            for box in r.boxes:
                idx   = int(box.cls[0])
                label = self.model.names[idx]
                conf  = float(box.conf[0])
                thr   = AppSettings.MIN_CONFIDENCE.get(label, 0.25)
                if label in targets and conf >= thr:
                    labels.append(label)
                    boxes.append((box.xyxy[0].cpu().numpy(), label, conf))

        if AppSettings.YAWN_SET.intersection(labels):
            labels = [l for l in labels if l != "distracted"]
            boxes  = [(b, lbl, c) for b, lbl, c in boxes if lbl != "distracted"]

        return labels, boxes
