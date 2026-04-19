from dataclasses import dataclass, field
from typing import List, Optional, Tuple

FRAME_RATE = 30

class AppSettings:
    L_EYE_IDX = [33, 160, 158, 133, 153, 144]
    R_EYE_IDX = [362, 385, 387, 263, 373, 380]
    MOUTH_TOP_PT, MOUTH_BOT_PT = 13, 14
    MOUTH_L_PT, MOUTH_R_PT = 61, 291

    EAR_CUTOFF = 0.21
    MAR_CUTOFF = 0.50

    EYE_STREAK = 15
    MOUTH_STREAK = 15
    HAND_MOUTH_STREAK = 15
    HAND_EYE_STREAK = 15
    YOLO_STREAK = 10
    FACE_GONE_STREAK = int(1.0 * FRAME_RATE)

    CAM_W, CAM_H = 1280, 720
    SHOW_DEBUG = True

    FACE_TASK_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    YOLO_WEIGHTS = "runs/detect/runs/detect/drowsiness_custom2/weights/best.pt"

    MIN_CONFIDENCE = {
        "phone": 0.40, "smoking": 0.55, "yawn": 0.25, "yawn_covered": 0.25,
        "NgapCheMieng": 0.25, "head drop": 0.25, "CuiDau": 0.25,
        "distracted": 0.50, "drowsy": 0.30, "awake": 0.30, "TinhTao": 0.30,
    }

    LABEL_TO_ALERT = {
        "phone": "SỬ DỤNG ĐIỆN THOẠI",
        "cell phone": "SỬ DỤNG ĐIỆN THOẠI",
        "DienThoai": "SỬ DỤNG ĐIỆN THOẠI",
        "NgheDienThoai": "SỬ DỤNG ĐIỆN THOẠI",
        "smoking": "ĐANG HÚT THUỐC",
        "smoke": "ĐANG HÚT THUỐC",
        "HutThuoc": "ĐANG HÚT THUỐC",
        "ThuocLa": "ĐANG HÚT THUỐC",
        "yawn": "ĐANG NGÁP",
        "Ngap": "ĐANG NGÁP",
        "NgapCheMieng": "NGÁP CHE MIỆNG",
        "CheMieng": "NGÁP CHE MIỆNG",
        "yawn_covered": "NGÁP CHE MIỆNG",
        "drowsy": "BUỒN NGỦ",
        "BuonNgu": "BUỒN NGỦ",
        "head drop": "GỤC ĐẦU",
        "CuiDau": "GỤC ĐẦU",
        "distracted": "MẤT TẬP TRUNG",
        "QuayMat": "MẤT TẬP TRUNG",
        "MatTapTrung": "MẤT TẬP TRUNG",
    }

    YAWN_SET = frozenset(
        {"yawn", "Ngap", "NgapCheMieng", "CheMieng", "yawn_covered"}
    )

    SKIP_LABELS = frozenset(
        {"drowsy", "BuonNgu", "yawn", "Ngap",
         "NgapCheMieng", "CheMieng", "yawn_covered",
         "head drop", "CuiDau", "QuayMat", "MatTapTrung"}
    )


@dataclass
class FrameResult:
    has_face: bool = False
    eye_ratio: Optional[float] = None
    mouth_ratio: Optional[float] = None
    eyes_shut: bool = False
    mouth_wide: bool = False
    palm_at_mouth: bool = False
    palm_at_eyes: bool = False
    found_labels: List[str] = field(default_factory=list)
    bbox_list: List[Tuple] = field(default_factory=list)
    mouth_center: Optional[Tuple[int, int]] = None
