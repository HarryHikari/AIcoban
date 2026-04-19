import cv2
import traceback
from typing import Dict
from settings import AppSettings, FrameResult
from analyzers import FaceTracker, HandRegionMonitor, YoloClassifier
from renderer import FramePainter


class StandaloneMonitor:
    def __init__(self):
        self.face_tracker   = FaceTracker()
        self.hand_monitor   = HandRegionMonitor()
        self.obj_classifier = YoloClassifier()
        self.painter        = FramePainter()
        self.frame_counts: Dict[str, int] = {}
        self.video_src = None

    def _init_capture(self):
        self.video_src = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.video_src.isOpened():
            raise RuntimeError("Không mở được camera.")
        self.video_src.set(cv2.CAP_PROP_FRAME_WIDTH,  AppSettings.CAM_W)
        self.video_src.set(cv2.CAP_PROP_FRAME_HEIGHT, AppSettings.CAM_H)

    _TOLERANCE = 4

    def _tick_counts(self, result: FrameResult):
        if result.has_face:
            self.frame_counts["eye"]   = self.frame_counts.get("eye", 0) + 1 if result.eyes_shut  else 0
            self.frame_counts["mouth"] = self.frame_counts.get("mouth", 0) + 1 if result.mouth_wide else 0
            self.frame_counts["face_loss"]   = 0
            self.frame_counts["_eye_miss"]   = 0
            self.frame_counts["_mouth_miss"] = 0
        else:
            self.frame_counts["_eye_miss"]   = self.frame_counts.get("_eye_miss",   0) + 1
            self.frame_counts["_mouth_miss"] = self.frame_counts.get("_mouth_miss", 0) + 1
            if self.frame_counts["_eye_miss"]   > self._TOLERANCE:
                self.frame_counts["eye"]   = 0
            if self.frame_counts["_mouth_miss"] > self._TOLERANCE:
                self.frame_counts["mouth"] = 0
            self.frame_counts["face_loss"] = self.frame_counts.get("face_loss", 0) + 1

        self.frame_counts["_hand_mouth"] = (
            self.frame_counts.get("_hand_mouth", 0) + 1 if result.palm_at_mouth else 0
        )
        self.frame_counts["_hand_eyes"] = (
            self.frame_counts.get("_hand_eyes", 0) + 1 if result.palm_at_eyes else 0
        )

        for label in result.found_labels:
            self.frame_counts[label] = self.frame_counts.get(label, 0) + 1
            self.frame_counts[f"_miss_{label}"] = 0

        active  = set(result.found_labels)
        _intern = {"eye", "mouth", "face_loss", "_hand_mouth", "_eye_miss", "_mouth_miss"}
        for label in list(self.frame_counts):
            if label.startswith("_miss_") or label in _intern:
                continue
            if label not in active:
                mk = f"_miss_{label}"
                self.frame_counts[mk] = self.frame_counts.get(mk, 0) + 1
                if self.frame_counts[mk] > self._TOLERANCE:
                    self.frame_counts[label] = 0

    def _check_face_gone(self) -> bool:
        return self.frame_counts.get("face_loss", 0) >= AppSettings.FACE_GONE_STREAK

    def _analyze_frame(self, frame) -> FrameResult:
        res = FrameResult()
        h, w = frame.shape[:2]

        res.found_labels, res.bbox_list = self.obj_classifier.run(frame)

        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        landmarks = self.face_tracker.run(rgb)

        mouth_pos    = None
        l_eye_pos    = None
        r_eye_pos    = None
        face_w_ratio = 0.25

        if landmarks:
            res.has_face  = True
            res.eye_ratio = (
                self.face_tracker.compute_ear(landmarks, AppSettings.L_EYE_IDX)
                + self.face_tracker.compute_ear(landmarks, AppSettings.R_EYE_IDX)
            ) / 2.0
            res.mouth_ratio = self.face_tracker.compute_mar(landmarks)
            res.eyes_shut   = res.eye_ratio  < AppSettings.EAR_CUTOFF
            res.mouth_wide  = res.mouth_ratio > AppSettings.MAR_CUTOFF

            mx = (landmarks[AppSettings.MOUTH_L_PT].x + landmarks[AppSettings.MOUTH_R_PT].x) / 2.0
            my = (landmarks[AppSettings.MOUTH_TOP_PT].y + landmarks[AppSettings.MOUTH_BOT_PT].y) / 2.0
            mouth_pos      = (mx, my)
            res.mouth_center = (int(mx * w), int(my * h))
            face_w_ratio   = abs(landmarks[AppSettings.MOUTH_R_PT].x - landmarks[AppSettings.MOUTH_L_PT].x) * 2.0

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
            rgb, mouth_pos, l_eye_pos, r_eye_pos, face_w_ratio
        )
        return res

    def execute(self):
        self._init_capture()
        print("Đang chạy ứng dụng... Nhấn 'q' để thoát.")

        while True:
            ok, frame = self.video_src.read()
            if not ok:
                break

            result  = self._analyze_frame(frame)
            self._tick_counts(result)
            display = self.painter.render(
                frame, result, self.frame_counts, self._check_face_gone()
            )

            cv2.imshow("Drowsiness Detection", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.video_src.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        StandaloneMonitor().execute()
    except Exception:
        traceback.print_exc()
