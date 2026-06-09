"""
Express Checkout v4 — 손 트래킹 개선 완전 통합
품목: 웰치스(welchs), 환타(fanta), 물(water), 콜라(cola)

[v4 변경 사항 — 손 트래킹 전면 개선]
  ① confidence 분리: detection 0.25(↓) / presence 0.60(↑) / tracking 0.50
     → 가려진 손은 더 잘 잡고, 코·귀 오탐은 presence 단계에서 제거
  ② 얼굴 exclusion zone: person bbox 상단 28%를 얼굴로 간주
     → 해당 영역 내 손 탐지 결과 즉시 폐기 (코 오탐 원천 차단)
  ③ 손 형태 유효성 검사 3중 필터
     - 손바닥 크기 (손목~중지MCP 거리 >= 화면 높이 2%)
     - bbox 가로세로 비율 (0.25 ~ 3.5)
     - 손가락 끝 분산도 (화면 너비 1.5% 이상 퍼져야 함)
  ④ 집기 제스처 다중 조건 OR
     - 핀치(엄지-검지 오므림) OR 감싸쥐기(손가락 3개 이상 굽힘)
     - 캔/병을 손바닥으로 감쌀 때도 인식
  ⑤ 손 메모리 버퍼 (HAND_MISS_GRACE=5프레임)
     - 음료를 집는 순간 손이 가려져도 이전 결과로 상태 유지
  ⑥ 접촉 중 손 bbox 동적 확장 (pad 30->50px)
     - 손가락이 물체 뒤로 숨어도 bbox가 음료를 포함

실행 순서:
  1. python cart_api.py           (터미널 1)
  2. python express_checkout_v4.py (터미널 2)
종료: 영상 창에서 q
"""

import os
import sys
import time
import socket
import urllib.request
import threading
from collections import defaultdict

import cv2
import numpy as np
import requests
import torch
import mediapipe as mp
import qrcode
from PIL import Image
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from ultralytics import YOLO


# ══════════════════════════════════════════════════════════════════
# 1. 하드웨어 디바이스
# ══════════════════════════════════════════════════════════════════
if torch.backends.mps.is_available():
    DEVICE = "mps"
    print("Apple Silicon MPS 가속")
elif torch.cuda.is_available():
    DEVICE = "0"
    print("NVIDIA GPU 가속")
else:
    DEVICE = "cpu"
    print("CPU 모드")


# ══════════════════════════════════════════════════════════════════
# 2. 설정값
# ══════════════════════════════════════════════════════════════════
CART_API_BASE   = "http://localhost:5000"
CART_API_ADD    = f"{CART_API_BASE}/cart/add"
CART_API_REMOVE = f"{CART_API_BASE}/cart/remove"
PICKING_API_URL = f"{CART_API_BASE}/picking/update"

TRAINED_MODEL = r"C:\cc\run\express_checkout_v4\weights\best.pt"

# 손-음료 겹침 임계값
OVERLAP_THRESHOLD = 0.30

# 집기 / 놓기 판정
PICK_FRAMES    = 18   # 연속 N프레임 집어야 HOLDING 진입
RELEASE_FRAMES = 20   # 연속 N프레임 손 떨어지면 내려놓기 확정
MISS_GRACE     = 6    # 상태머신 탐지 끊김 허용 프레임

# [v4 신규] 손 관련 상수
HAND_MISS_GRACE   = 5     # 손 메모리 버퍼 유지 프레임
HAND_PAD_NORMAL   = 30    # 기본 손 bbox 패딩(px)  22->30
HAND_PAD_TOUCHING = 50    # 음료 접촉 중 bbox 패딩(px)
FACE_ZONE_RATIO   = 0.28  # person bbox 상단 몇 %를 얼굴로 볼 것인가

# 음료 탐지 메모리 버퍼
DRINK_MEMORY_FRAMES = 8

# 결제 / 쿨다운
COOLDOWN_SEC        = 2.5
EDGE_PAD            = 60
RECOGNITION_TIMEOUT = 6.0

# 추론
ITEM_DETECT_EVERY = 2
INFER_IMGSZ       = 416

PRICE_MAP = {
    "welchs": 2000,
    "fanta" : 1500,
    "water" : 1000,
    "cola"  : 1500,
    "bottle": 1200,
    "cup"   : 1200,
}
DEFAULT_PRICE = 1500

PALETTE = [
    ( 60,  80, 220), ( 60, 200, 120), (200, 140,  60),
    (160,  80, 220), (220, 180,  60), (220,  80,  60),
]

def pid_color(pid: int) -> tuple:
    return PALETTE[(pid - 1) % len(PALETTE)]


# ══════════════════════════════════════════════════════════════════
# 3. 모델 로드
# ══════════════════════════════════════════════════════════════════
USE_HALF = DEVICE not in ("cpu", "mps")

yolo_person = YOLO("yolo11n.pt")

if os.path.exists(TRAINED_MODEL):
    yolo_item    = YOLO(TRAINED_MODEL)
    ITEM_CLASSES = None
    print(f"학습 모델: {TRAINED_MODEL}")
else:
    yolo_item    = YOLO("yolo11n.pt")
    ITEM_CLASSES = [39, 41]
    print("학습 모델 없음 -> COCO 폴백 (bottle/cup)")

if USE_HALF:
    yolo_person.model.half()
    yolo_item.model.half()


# ══════════════════════════════════════════════════════════════════
# 4. MediaPipe HandLandmarker — [v4] confidence 분리
# ══════════════════════════════════════════════════════════════════
MP_MODEL_PATH = "hand_landmarker.task"
MP_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
if not os.path.exists(MP_MODEL_PATH):
    print("hand_landmarker.task 다운로드 중...")
    urllib.request.urlretrieve(MP_MODEL_URL, MP_MODEL_PATH)
    print("완료")

hands = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MP_MODEL_PATH),
    running_mode=VisionTaskRunningMode.VIDEO,
    num_hands=4,
    # [v4] 탐지는 낮게(가려진 손도 후보), 추적/존재는 높게(오탐 차단)
    min_hand_detection_confidence=0.25,  # 0.35 -> 0.25 : 가려진 손 탐지
    min_hand_presence_confidence=0.60,  # 0.35 -> 0.60 : 코/귀 오탐 차단
    min_tracking_confidence=0.50,       # 0.35 -> 0.50 : 추적 안정화
))

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


# ══════════════════════════════════════════════════════════════════
# 5. 서버 IP 감지
# ══════════════════════════════════════════════════════════════════
def _get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

SERVER_IP = _get_local_ip()
print(f"서버 IP: {SERVER_IP}")


# ══════════════════════════════════════════════════════════════════
# 6. 상태 변수
# ══════════════════════════════════════════════════════════════════
qr_shown  : set = set()
qr_images : dict[int, np.ndarray] = {}

shelf_zone   = None
user_zone    = None
setting_zone = None
zone_start   = None

# 고객별 상태 머신
person_state    : dict[int, str]   = defaultdict(lambda: "idle")
pick_counter    : dict[int, int]   = defaultdict(int)
release_counter : dict[int, int]   = defaultdict(int)
miss_counter    : dict[int, int]   = defaultdict(int)
holding_item         : dict[int, str]  = {}
pick_item_buf        : dict[int, str]  = {}
person_was_in_uzone  : dict[int, bool] = {}  # user zone 진입/이탈 전환 감지
person_cart_added    : dict[int, bool] = {}  # user zone 진입 시 담기 완료 여부

person_carts    : dict[int, list]  = {}
last_add_times  : dict[int, float] = {}
last_seen_times : dict[int, float] = {}

# 음료 탐지 메모리 버퍼 [(bbox, name, conf, age)]
drink_memory: list[tuple] = []

# [v4] 손 메모리 버퍼 {pid: (touching, grabbing, open_h, item_name, item_bbox, hbbox)}
hand_memory   : dict[int, tuple] = {}
hand_miss_cnt : dict[int, int]   = defaultdict(int)


# ══════════════════════════════════════════════════════════════════
# 7. 마우스 콜백
# ══════════════════════════════════════════════════════════════════
def mouse_callback(event, x, y, flags, param):
    global shelf_zone, user_zone, zone_start, setting_zone
    if setting_zone in ("shelf", "user"):
        if event == cv2.EVENT_LBUTTONDOWN:
            zone_start = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and zone_start:
            zone = (
                min(zone_start[0], x), min(zone_start[1], y),
                max(zone_start[0], x), max(zone_start[1], y),
            )
            if setting_zone == "shelf":
                shelf_zone = zone
                print(f"매대 영역: {shelf_zone}")
            else:
                user_zone = zone
                print(f"사용자 존: {user_zone}")
            setting_zone = None
            zone_start   = None


# ══════════════════════════════════════════════════════════════════
# 8. QR 헬퍼
# ══════════════════════════════════════════════════════════════════
def make_qr_img(pid: int, size: int = 140) -> np.ndarray:
    url    = f"http://{SERVER_IP}:5000/cart/{pid}"
    qr_pil = qrcode.make(url).resize((size, size), Image.NEAREST).convert("L")
    return cv2.cvtColor(np.array(qr_pil, dtype=np.uint8), cv2.COLOR_GRAY2BGR)


def wait_for_initial_scan() -> int | None:
    pid = 1
    url = f"http://{SERVER_IP}:5000/cart/{pid}"
    qr_pil = qrcode.make(url).resize((280, 280), Image.NEAREST).convert("L")
    qr_arr = cv2.cvtColor(np.array(qr_pil, dtype=np.uint8), cv2.COLOR_GRAY2BGR)
    print(f"QR: {url}")
    while True:
        screen = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(screen, "Express Checkout",
                    (145,55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        dot = "." * (int(time.time() * 2) % 4)
        cv2.putText(screen, f"QR 스캔으로 쇼핑 시작{dot}",
                    (130,95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160,220,160), 1)
        screen[110:390, 180:460] = qr_arr
        cv2.putText(screen, "스캔하면 카메라가 켜집니다",
                    (155,415), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120,180,120), 1)
        cv2.putText(screen, url,
                    (55,448), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80,80,180), 1)
        cv2.putText(screen, "q: 종료",
                    (275,472), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100,100,100), 1)
        try:
            requests.get(f"{CART_API_BASE}/cart", timeout=0.3)
            server_ok = True
        except Exception:
            server_ok = False
        sc = (60,200,60) if server_ok else (0,60,220)
        st = "Server: OK" if server_ok else "cart_api.py 먼저 실행하세요!"
        cv2.putText(screen, st, (10,18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, sc, 1)
        cv2.imshow("Express Checkout System MVP", screen)
        key = cv2.waitKey(300) & 0xFF
        if key == ord("q"):
            return None
        if server_ok:
            try:
                r = requests.get(f"{CART_API_BASE}/connected/{pid}", timeout=0.3)
                if r.json().get("connected"):
                    qr_images[pid] = make_qr_img(pid)
                    qr_shown.add(pid)
                    return pid
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════════
# 9. 카메라 초기화
# ══════════════════════════════════════════════════════════════════
def _safe_read(c: cv2.VideoCapture):
    try:
        ret, frame = c.read()
        if ret and frame is not None and frame.size > 0:
            return True, frame
    except cv2.error:
        pass
    return False, None


def _open_camera() -> cv2.VideoCapture:
    for idx in range(4):
        c = cv2.VideoCapture(idx)
        if not c.isOpened():
            c.release()
            continue
        ret, _ = _safe_read(c)
        if ret:
            print(f"카메라 연결: index {idx}")
            return c
        c.release()
    print("카메라를 찾을 수 없습니다.")
    hands.close()
    cv2.destroyAllWindows()
    sys.exit(1)


def _set_resolution(c, rw, rh):
    orig_w = int(c.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    c.set(cv2.CAP_PROP_FRAME_WIDTH,  rw)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, rh)
    for _ in range(5):
        ret, frame = _safe_read(c)
        if ret:
            ah, aw = frame.shape[:2]
            print(f"해상도: {aw}x{ah}")
            return
    c.set(cv2.CAP_PROP_FRAME_WIDTH,  orig_w)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, orig_h)


# ══════════════════════════════════════════════════════════════════
# 10. 기하 유틸리티
# ══════════════════════════════════════════════════════════════════

def iou_min(b1: tuple, b2: tuple) -> float:
    """교집합 / min(면적) — 작은 박스 기준 겹침"""
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / max(min(a1, a2), 1)


def containment(inner: tuple, outer: tuple) -> float:
    """inner 중 outer에 포함된 비율"""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    a = (inner[2]-inner[0]) * (inner[3]-inner[1])
    return inter / max(a, 1)


def best_item_overlap(hbbox: tuple, detections: list) -> tuple:
    """손 bbox와 가장 많이 겹치는 음료 반환 (iou, cont, bbox, name)"""
    best_score = best_iou = best_cont = 0.0
    best_bbox = best_name = None
    for dbbox, dname in detections:
        v_iou  = iou_min(hbbox, dbbox)
        v_cont = containment(dbbox, hbbox)
        score  = max(v_iou, v_cont * 0.85)
        if score > best_score:
            best_score = score
            best_iou   = v_iou
            best_cont  = v_cont
            best_bbox  = dbbox
            best_name  = dname
    return best_iou, best_cont, best_bbox, best_name


def hand_bbox(landmarks, img_w: int, img_h: int, pad: int = HAND_PAD_NORMAL) -> tuple:
    xs = [lm.x * img_w for lm in landmarks]
    ys = [lm.y * img_h for lm in landmarks]
    return (
        max(0,     int(min(xs)) - pad),
        max(0,     int(min(ys)) - pad),
        min(img_w, int(max(xs)) + pad),
        min(img_h, int(max(ys)) + pad),
    )


def point_in_bbox(px, py, bbox) -> bool:
    return bbox[0] <= px <= bbox[2] and bbox[1] <= py <= bbox[3]


def assign_person(cx: int, cy: int, tracked: dict) -> int | None:
    if not tracked:
        return None
    for pid, bbox in tracked.items():
        if point_in_bbox(cx, cy, bbox):
            return pid
    return min(tracked, key=lambda p: (
        (cx-(tracked[p][0]+tracked[p][2])//2)**2 +
        (cy-(tracked[p][1]+tracked[p][3])//2)**2
    ))


def bbox_center(bbox: tuple) -> tuple:
    return (bbox[0]+bbox[2])//2, (bbox[1]+bbox[3])//2


def in_shelf(bbox: tuple) -> bool:
    if not shelf_zone:
        return False
    cx, cy = bbox_center(bbox)
    return (shelf_zone[0] <= cx <= shelf_zone[2] and
            shelf_zone[1] <= cy <= shelf_zone[3])


def in_checkout_edge(bbox: tuple, fw: int, fh: int) -> bool:
    x1, y1, x2, y2 = bbox
    return (x1 <= EDGE_PAD or x2 >= fw-EDGE_PAD or
            y1 <= EDGE_PAD or y2 >= fh-EDGE_PAD)


def in_user_zone(bbox: tuple) -> bool:
    """사람 bbox 중심이 user_zone 안에 있으면 True. user_zone 미설정 시 False."""
    if not user_zone:
        return False
    cx, cy = bbox_center(bbox)
    return (user_zone[0] <= cx <= user_zone[2] and
            user_zone[1] <= cy <= user_zone[3])


# ══════════════════════════════════════════════════════════════════
# 11. [v4] 손 필터 함수 3종
# ══════════════════════════════════════════════════════════════════

def get_face_zones(tracked_persons: dict) -> list:
    """
    [v4] 각 고객의 얼굴 추정 영역 반환.
    person bbox 상단 FACE_ZONE_RATIO 를 얼굴 영역으로 간주.
    코/귀 오탐 배제에 사용.
    """
    zones = []
    for pid, (x1, y1, x2, y2) in tracked_persons.items():
        face_h = int((y2 - y1) * FACE_ZONE_RATIO)
        zones.append((x1, y1, x2, y1 + face_h))
    return zones


def is_in_face_zone(hbbox: tuple, face_zones: list) -> bool:
    """
    [v4] 손 bbox 중심이 얼굴 영역 안이면 True -> 폐기 대상.
    """
    hcx = (hbbox[0] + hbbox[2]) // 2
    hcy = (hbbox[1] + hbbox[3]) // 2
    for (fx1, fy1, fx2, fy2) in face_zones:
        if fx1 <= hcx <= fx2 and fy1 <= hcy <= fy2:
            return True
    return False


def is_valid_hand_shape(landmarks, img_w: int, img_h: int,
                        is_touching: bool = False) -> bool:
    """
    [v4 수정] 손 형태 유효성 검사.
    코/귀/작은 피부 패턴 오탐 차단이 목적 — 집기 자세를 막으면 안 됨.

    검사 1만 항상 적용 (크기 미달 = 확실한 오탐).
    검사 2·3은 음료와 접촉 중일 때 건너뜀 — 쥘 때는 손가락이 모여
    분산도가 낮아지고, 카메라 각도에 따라 비율이 극단적으로 변하기 때문.
    """
    # 1. 손바닥 크기: 손목(0)~중지MCP(9) 거리 >= 화면 높이 1.5%
    #    (2% → 1.5%로 완화: 멀리서 잡을 때도 통과)
    palm_px = abs(landmarks[9].x - landmarks[0].x) * img_w
    palm_py = abs(landmarks[9].y - landmarks[0].y) * img_h
    palm_size = (palm_px**2 + palm_py**2) ** 0.5
    if palm_size < img_h * 0.015:
        return False

    # 접촉 중이면 2·3 검사 생략 — 집기 자세를 오탐으로 걸러내지 않도록
    if is_touching:
        return True

    # 2. bbox 가로세로 비율: 극단적으로 좁거나 넓은 경우만 걸러냄
    #    (0.25~3.5 → 0.15~5.0 으로 완화: 기울어진 손, 옆으로 잡기 허용)
    xs = [lm.x * img_w for lm in landmarks]
    ys = [lm.y * img_h for lm in landmarks]
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    if bh < 1 or bw < 1:
        return False
    ratio = bw / bh
    if not (0.15 < ratio < 5.0):
        return False

    # 3. 손가락 끝 분산: 손가락이 완전히 한 점에 몰린 경우만 걸러냄
    #    (1.5% → 0.8%로 완화: 쥔 상태에서도 어느 정도 퍼짐이 있음)
    tips = [landmarks[i] for i in [4, 8, 12, 16, 20]]
    tip_xs = [t.x * img_w for t in tips]
    tip_ys = [t.y * img_h for t in tips]
    spread = ((max(tip_xs)-min(tip_xs))**2 + (max(tip_ys)-min(tip_ys))**2) ** 0.5
    if spread < img_w * 0.008:
        return False

    return True


# ══════════════════════════════════════════════════════════════════
# 12. [v4] 집기 제스처 — 다중 조건 OR
# ══════════════════════════════════════════════════════════════════

def is_pinch_grip(landmarks, ratio: float = 0.42) -> bool:
    """
    핀치: 엄지(4)-검지(8) 거리를 손바닥 크기로 정규화.
    손가락을 오므려 잡는 경우 인식.
    """
    palm_dx = landmarks[9].x - landmarks[0].x
    palm_dy = landmarks[9].y - landmarks[0].y
    palm    = (palm_dx**2 + palm_dy**2) ** 0.5
    if palm < 0.01:
        return False
    dx = landmarks[4].x - landmarks[8].x
    dy = landmarks[4].y - landmarks[8].y
    return ((dx**2 + dy**2) ** 0.5) / palm < ratio


def is_curl_grip(landmarks) -> bool:
    """
    [v4 수정] 감싸쥐기: 검지~소지 중 3개 이상 굽힘.

    y 좌표 직접 비교 대신 손목(0) 기준 거리를 사용.
    카메라가 기울어져 있거나 손이 옆으로 향해도 올바르게 판정.

    원리: 손가락을 굽히면 끝(tip)이 손목에서 멀어지는 게 아니라
    손등 방향이 아닌 손바닥 방향으로 이동 → MCP 관절보다
    손목에 가까워짐. 즉 dist(tip, wrist) < dist(mcp, wrist) 이면 굽힌 것.
    """
    tips = [8,  12, 16, 20]   # 손가락 끝
    mcps = [5,   9, 13, 17]   # 손가락 MCP 관절 (손바닥~손가락 경계)
    wx, wy = landmarks[0].x, landmarks[0].y   # 손목

    def dist2(a, b):
        return (a.x - b.x)**2 + (a.y - b.y)**2

    curled = sum(
        1 for tip_i, mcp_i in zip(tips, mcps)
        if dist2(landmarks[tip_i], landmarks[0]) < dist2(landmarks[mcp_i], landmarks[0])
    )
    return curled >= 3


def is_any_grip(landmarks) -> bool:
    """[v4] 핀치 OR 감싸쥐기 — 둘 중 하나면 집기로 인정"""
    return is_pinch_grip(landmarks) or is_curl_grip(landmarks)


def is_open_hand(landmarks) -> bool:
    """
    [v4 수정] 손가락 3개 이상 펴짐 -> 놓기 제스처.
    y 비교 대신 손목 기준 거리 사용 (카메라 각도 무관).
    펴진 손가락: tip이 MCP보다 손목에서 멀리 있음.
    """
    tips = [8,  12, 16, 20]
    mcps = [5,   9, 13, 17]

    def dist2(a, b):
        return (a.x - b.x)**2 + (a.y - b.y)**2

    extended = sum(
        1 for tip_i, mcp_i in zip(tips, mcps)
        if dist2(landmarks[tip_i], landmarks[0]) > dist2(landmarks[mcp_i], landmarks[0])
    )
    return extended >= 3


# ══════════════════════════════════════════════════════════════════
# 13. 그리기 함수
# ══════════════════════════════════════════════════════════════════

def draw_hand(frame, landmarks, fw, fh, color):
    pts = [(int(lm.x * fw), int(lm.y * fh)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, color, -1)


def draw_person_cart(frame, pid: int, items: list, pbbox: tuple, color: tuple):
    if not items:
        return
    counts, total = {}, 0
    for it in items:
        counts[it["name"]] = counts.get(it["name"], 0) + 1
        total += it["price"]
    lines = [f"{n}  x{q}" for n, q in counts.items()]
    lines.append(f"Total: {total:,}W")
    pad, lh, pw = 6, 20, 210
    ph = pad * 2 + len(lines) * lh
    px, py = pbbox[0], max(0, pbbox[1] - ph - 6)
    ov = frame.copy()
    cv2.rectangle(ov, (px, py), (px+pw, py+ph), (15,15,25), -1)
    cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (px,py), (px+pw, py+ph), color, 1)
    cv2.putText(frame, f"ID:{pid} CART", (px+pad, py+pad+lh-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    for i, line in enumerate(lines):
        tc = color if i == len(lines)-1 else (210,210,210)
        cv2.putText(frame, line, (px+pad, py+pad+lh*(i+1)-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, tc, 1)


def draw_state_bar(frame, pid: int, state: str,
                   counter: int, total: int,
                   hbbox: tuple, item_name: str, color: tuple):
    hx1, _, hx2, hy2 = hbbox
    bar_w  = max(hx2-hx1, 90)
    bx, by = hx1, hy2+8
    ratio  = min(counter / max(total, 1), 1.0)
    bar_col = {
        "picking"  : (0, 210, 100),
        "holding"  : color,
        "releasing": (0, 165, 255),
    }.get(state, color)
    cv2.rectangle(frame, (bx,by), (bx+bar_w, by+12), (40,40,40), -1)
    cv2.rectangle(frame, (bx,by), (bx+int(bar_w*ratio), by+12), bar_col, -1)
    labels = {
        "picking"  : f"ID:{pid} PICKING [{item_name}] {counter}/{total}",
        "holding"  : f"ID:{pid} HOLDING [{item_name}]",
        "releasing": f"ID:{pid} RELEASING {counter}/{total}",
    }
    cv2.putText(frame, labels.get(state, ""),
                (bx, by+26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_col, 1)


def draw_checkout_zone(frame, fw, fh):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (EDGE_PAD, fh), (0,200,255), -1)
    cv2.rectangle(overlay, (fw-EDGE_PAD,0), (fw, fh), (0,200,255), -1)
    cv2.rectangle(overlay, (0,0), (fw, EDGE_PAD), (0,200,255), -1)
    cv2.rectangle(overlay, (0,fh-EDGE_PAD), (fw, fh), (0,200,255), -1)
    cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
    cv2.rectangle(frame, (EDGE_PAD,EDGE_PAD), (fw-EDGE_PAD, fh-EDGE_PAD), (0,200,255), 1)
    cv2.putText(frame, "CHECKOUT ZONE",
                (fw//2-80, EDGE_PAD-6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,200,255), 1)


def draw_face_zones_debug(frame, face_zones: list):
    """디버그: 얼굴 배제 영역을 빨간 점선으로 표시"""
    for (fx1, fy1, fx2, fy2) in face_zones:
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 0, 180), 1)
        cv2.putText(frame, "face zone", (fx1+2, fy1+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,0,180), 1)


# ══════════════════════════════════════════════════════════════════
# 14. API 헬퍼
# ══════════════════════════════════════════════════════════════════

def _api(method: str, url: str, **kwargs):
    def _call():
        try:
            getattr(requests, method)(url, timeout=1.5, **kwargs)
        except Exception:
            pass
    threading.Thread(target=_call, daemon=True).start()

def _remove_from_cart_api(pid, item_name):
    _api("post", CART_API_REMOVE, json={"name": item_name, "person_id": int(pid)})

def _add_to_cart_api(pid, item_name, price):
    _api("post", CART_API_ADD,
         json={"name": item_name, "price": price, "person_id": int(pid)})

def _clear_person_cart_api(pid):
    _api("post", f"{CART_API_BASE}/cart/clear/{pid}")

def _auto_checkout_api(pid):
    _api("post", f"{CART_API_BASE}/cart/checkout/{pid}")

def _send_picking_api(payload: dict):
    _api("post", PICKING_API_URL, json=payload)


def cart_add(pid: int, item_name: str) -> bool:
    if time.time() - last_add_times.get(pid, 0) < COOLDOWN_SEC:
        return False
    price = PRICE_MAP.get(item_name, DEFAULT_PRICE)
    person_carts.setdefault(pid, []).append({"name": item_name, "price": price})
    last_add_times[pid] = time.time()
    _add_to_cart_api(pid, item_name, price)
    print(f"[추가] 고객 {pid} <- {item_name} ({price:,}원)")
    return True


def cart_remove(pid: int, item_name: str) -> bool:
    cart = person_carts.get(pid, [])
    for i, it in enumerate(cart):
        if it["name"] == item_name:
            cart.pop(i)
            _remove_from_cart_api(pid, item_name)
            print(f"[제거] 고객 {pid} -> {item_name} (잔여 {len(cart)}개)")
            return True
    return False


def cart_auto_checkout(pid: int):
    items = person_carts.get(pid, [])
    if items:
        total = sum(i["price"] for i in items)
        print(f"[자동결제] 고객 {pid}  {total:,}원  ({len(items)}개)")
        _auto_checkout_api(pid)
    person_carts.pop(pid, None)
    last_add_times.pop(pid, None)


# ══════════════════════════════════════════════════════════════════
# 15. 상태 머신
# ══════════════════════════════════════════════════════════════════

def update_state(pid: int,
                 touching: bool,
                 grabbing: bool,
                 open_hand_flag: bool,
                 item_name,
                 item_bbox,
                 hbbox,
                 now: float) -> tuple:
    state = person_state[pid]
    p_cnt = pick_counter[pid]
    r_cnt = release_counter[pid]
    m_cnt = miss_counter[pid]

    if state == "idle":
        miss_counter[pid] = 0
        if grabbing and touching and item_name:
            person_state[pid]    = "picking"
            pick_counter[pid]    = 1
            pick_item_buf[pid]   = item_name
            release_counter[pid] = 0

    elif state == "picking":
        cur_item = pick_item_buf.get(pid)
        if item_name and item_name != cur_item:
            pick_counter[pid]  = 0
            pick_item_buf[pid] = item_name
            miss_counter[pid]  = 0
            return state, pick_counter[pid], r_cnt

        if grabbing and touching:
            miss_counter[pid] = 0
            p_cnt += 1
            pick_counter[pid] = p_cnt
            if p_cnt >= PICK_FRAMES:
                holding_item[pid]    = cur_item or item_name
                person_state[pid]    = "holding"
                pick_counter[pid]    = 0
                miss_counter[pid]    = 0
        else:
            m_cnt += 1
            miss_counter[pid] = m_cnt
            if m_cnt > MISS_GRACE:
                person_state[pid] = "idle"
                pick_counter[pid] = 0
                miss_counter[pid] = 0
                pick_item_buf.pop(pid, None)

    elif state == "holding":
        if open_hand_flag or not touching:
            m_cnt += 1
            miss_counter[pid] = m_cnt
            if m_cnt > MISS_GRACE:
                person_state[pid]    = "releasing"
                release_counter[pid] = 1
                miss_counter[pid]    = 0
        else:
            miss_counter[pid] = 0

    elif state == "releasing":
        held = holding_item.get(pid, "")
        if grabbing and touching:
            person_state[pid]    = "holding"
            release_counter[pid] = 0
            miss_counter[pid]    = 0
        else:
            r_cnt += 1
            release_counter[pid] = r_cnt
            if r_cnt >= RELEASE_FRAMES:
                if item_bbox and in_shelf(item_bbox):
                    cart_remove(pid, held)
                    print("   -> 매대 복귀: 장바구니에서 제거")
                else:
                    print("   -> 비매대 내려놓기: 카트 유지")
                holding_item.pop(pid, None)
                person_state[pid]    = "idle"
                release_counter[pid] = 0
                pick_item_buf.pop(pid, None)

    return person_state[pid], pick_counter[pid], release_counter[pid]


# ══════════════════════════════════════════════════════════════════
# 16. 음료 메모리 버퍼
# ══════════════════════════════════════════════════════════════════

def update_drink_memory(fresh: list) -> list:
    global drink_memory
    matched = set()
    for fbbox, fname, fconf in fresh:
        best_v, best_mi = 0.0, -1
        for mi, (mb, mn, mc, age) in enumerate(drink_memory):
            v = iou_min(fbbox, mb)
            if v > best_v:
                best_v, best_mi = v, mi
        if best_v > 0.25 and best_mi >= 0:
            drink_memory[best_mi] = (fbbox, fname, fconf, 0)
            matched.add(best_mi)
        else:
            drink_memory.append((fbbox, fname, fconf, 0))
    updated = []
    for mi, (mb, mn, mc, age) in enumerate(drink_memory):
        new_age = age if mi in matched else age + 1
        if new_age <= DRINK_MEMORY_FRAMES:
            updated.append((mb, mn, mc, new_age))
    drink_memory = updated
    return [(mb, mn) for mb, mn, mc, age in drink_memory]


# ══════════════════════════════════════════════════════════════════
# 17. [v4] 손 메모리 버퍼
# ══════════════════════════════════════════════════════════════════

def update_hand_memory(pid: int, detected: bool, data) -> tuple | None:
    """
    [v4] 손 탐지 결과를 메모리에 보관.
    detected=True  -> 새 결과 저장, miss 카운터 리셋
    detected=False -> miss 카운터 증가, HAND_MISS_GRACE 이내면 이전 결과 반환
    반환값이 None이면 손 없음으로 처리.
    """
    if detected and data is not None:
        hand_memory[pid]   = data
        hand_miss_cnt[pid] = 0
        return data
    else:
        hand_miss_cnt[pid] = hand_miss_cnt.get(pid, 0) + 1
        if hand_miss_cnt[pid] <= HAND_MISS_GRACE and pid in hand_memory:
            return hand_memory[pid]
        else:
            hand_memory.pop(pid, None)
            return None


# ══════════════════════════════════════════════════════════════════
# 18. 실행 준비
# ══════════════════════════════════════════════════════════════════
cv2.namedWindow("Express Checkout System MVP")
cv2.setMouseCallback("Express Checkout System MVP", mouse_callback)

initial_pid = wait_for_initial_scan()
if initial_pid is None:
    hands.close()
    cv2.destroyAllWindows()
    print("종료.")
    sys.exit(0)

cap = _open_camera()
_set_resolution(cap, 1280, 720)

# ══════════════════════════════════════════════════════════════════
# 19. 메인 루프
# ══════════════════════════════════════════════════════════════════
prev_time   = time.time()
start_time  = prev_time
frame_count = 0
item_detections: list[tuple] = []
debug_face_zones = True   # True=얼굴 배제 영역 시각화, d키로 토글

print("\n Express Checkout v4 시작")
print("  q: 종료 | s: 매대존 설정 | u: 사용자존 설정 | d: 얼굴존 디버그 | ESC: 취소/삭제")

while True:
    ret, frame = _safe_read(cap)
    if not ret:
        continue

    fh, fw = frame.shape[:2]
    now    = time.time()
    mp_ts  = int((now - start_time) * 1000)
    frame_count += 1

    draw_checkout_zone(frame, fw, fh)

    # ══ STEP 1. 사람 추적 ════════════════════════════════════════
    track_res = yolo_person.track(
        frame, persist=True, classes=[0],
        conf=0.35, iou=0.5, imgsz=INFER_IMGSZ,
        half=USE_HALF, tracker="bytetrack.yaml",
        verbose=False, device=DEVICE,
    )

    tracked_persons: dict[int, tuple] = {}
    if track_res[0].boxes.id is not None:
        for box, pid in zip(track_res[0].boxes.xyxy.cpu().numpy(),
                            track_res[0].boxes.id.cpu().numpy().astype(int)):
            x1, y1, x2, y2 = map(int, box)
            tracked_persons[pid] = (x1, y1, x2, y2)
            color = pid_color(pid)
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            cv2.putText(frame, f"Customer ID:{pid}",
                        (x1+4, y1+22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if pid not in qr_shown:
                qr_shown.add(pid)
                qr_images[pid] = make_qr_img(pid)
                print(f"QR: http://{SERVER_IP}:5000/cart/{pid}")
            if pid in qr_images:
                qi = qr_images[pid]
                qh, qw_ = qi.shape[:2]
                ox = max(0, min(x2, fw-qw_))
                oy = max(0, min(y1, fh-qh))
                frame[oy:oy+qh, ox:ox+qw_] = qi

            if person_carts.get(pid):
                draw_person_cart(frame, pid, person_carts[pid], (x1,y1,x2,y2), color)

    for pid in tracked_persons:
        last_seen_times[pid] = now

    # 타임아웃
    for pid in list(last_seen_times.keys()):
        if now - last_seen_times[pid] > RECOGNITION_TIMEOUT:
            print(f"[타임아웃] 고객 {pid}")
            holding_item.pop(pid, None)
            person_carts.pop(pid, None)
            last_add_times.pop(pid, None)
            person_state[pid]    = "idle"
            pick_counter[pid]    = 0
            release_counter[pid] = 0
            miss_counter[pid]    = 0
            hand_memory.pop(pid, None)
            hand_miss_cnt[pid]   = 0
            _clear_person_cart_api(pid)
            last_seen_times.pop(pid, None)

    for gpid in set(qr_shown) - set(tracked_persons.keys()):
        qr_shown.discard(gpid)
        qr_images.pop(gpid, None)

    # ── [v4] 얼굴 배제 영역 계산 ───────────────────────────────
    face_zones = get_face_zones(tracked_persons)
    if debug_face_zones:
        draw_face_zones_debug(frame, face_zones)

    # ══ STEP 2. 음료 탐지 ════════════════════════════════════════
    if frame_count % ITEM_DETECT_EVERY == 0:
        kw: dict = dict(conf=0.12, iou=0.45, imgsz=INFER_IMGSZ,
                        half=USE_HALF, verbose=False, device=DEVICE)
        if ITEM_CLASSES:
            kw["classes"] = ITEM_CLASSES
        res = yolo_item(frame, **kw)
        fresh = []
        for box, cls, conf_v in zip(res[0].boxes.xyxy.cpu().numpy(),
                                     res[0].boxes.cls.cpu().numpy(),
                                     res[0].boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            fresh.append(((x1,y1,x2,y2), yolo_item.names[int(cls)], float(conf_v)))
        item_detections = update_drink_memory(fresh)
    else:
        item_detections = update_drink_memory([])

    for (x1,y1,x2,y2), dname in item_detections:
        age = next((a for mb,mn,mc,a in drink_memory
                    if mn==dname and mb==(x1,y1,x2,y2)), 0)
        dc = (0,80,255) if age == 0 else (0,130,180)
        cv2.rectangle(frame, (x1,y1), (x2,y2), dc, 2)
        sfx = "" if age == 0 else f" (mem+{age})"
        cv2.putText(frame, f"{dname}{sfx}", (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, dc, 2)

    if shelf_zone:
        cv2.rectangle(frame,
                      (shelf_zone[0],shelf_zone[1]),
                      (shelf_zone[2],shelf_zone[3]),
                      (0,0,200), 2)
        cv2.putText(frame, "SHELF ZONE",
                    (shelf_zone[0]+4, shelf_zone[1]+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,200), 2)

    if user_zone:
        cv2.rectangle(frame,
                      (user_zone[0],user_zone[1]),
                      (user_zone[2],user_zone[3]),
                      (0,200,80), 2)
        cv2.putText(frame, "USER ZONE",
                    (user_zone[0]+4, user_zone[1]+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,200,80), 2)

    # ══ STEP 3. 손 탐지 + [v4] 필터링 ═══════════════════════════
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hand_res = hands.detect_for_video(mp_image, mp_ts)

    raw_frame_hand: dict[int, tuple] = {}

    if hand_res.hand_landmarks:
        for landmarks, handedness in zip(hand_res.hand_landmarks,
                                          hand_res.handedness):
            # 랜드마크 좌표 사전 계산
            lm_xs = [lm.x * fw for lm in landmarks]
            lm_ys = [lm.y * fh for lm in landmarks]
            approx_bbox = (int(min(lm_xs)), int(min(lm_ys)),
                           int(max(lm_xs)), int(max(lm_ys)))

            # ── [v4] 필터 1: 얼굴 배제 영역 ─────────────────────
            if is_in_face_zone(approx_bbox, face_zones):
                cv2.putText(frame, "FACE(skip)",
                            (approx_bbox[0], approx_bbox[1]-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,180), 1)
                continue

            # ── 접촉 여부 먼저 판단 (패딩 결정 + 형태 검사 면제에 필요) ─
            tmp_hbbox = hand_bbox(landmarks, fw, fh, pad=HAND_PAD_NORMAL)
            v_iou_tmp, v_cont_tmp, _, _ = best_item_overlap(tmp_hbbox, item_detections)
            touching_tmp = max(v_iou_tmp, v_cont_tmp * 0.85) >= OVERLAP_THRESHOLD

            # ── [v4] 필터 2: 손 형태 유효성 ─────────────────────
            # 음료 접촉 중이면 집기 자세 보호를 위해 형태 검사 완화 적용
            if not is_valid_hand_shape(landmarks, fw, fh, is_touching=touching_tmp):
                cv2.putText(frame, "invalid(skip)",
                            (approx_bbox[0], approx_bbox[1]-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100,100,100), 1)
                continue

            # ── [v4] 접촉 중이면 패딩 확장 ──────────────────────
            pad   = HAND_PAD_TOUCHING if touching_tmp else HAND_PAD_NORMAL
            hbbox = hand_bbox(landmarks, fw, fh, pad=pad)

            # ── 제스처 분류 ──────────────────────────────────────
            # [v4] 핀치 OR 감싸쥐기
            grabbing = is_any_grip(landmarks)
            open_h   = is_open_hand(landmarks)
            side     = "R" if handedness[0].category_name == "Right" else "L"
            hcx      = (hbbox[0]+hbbox[2]) // 2
            hcy      = (hbbox[1]+hbbox[3]) // 2
            owner_id = assign_person(hcx, hcy, tracked_persons)
            base_col = pid_color(owner_id) if owner_id else (160,160,160)

            # 최종 겹침 계산 (확장 패딩 적용 후)
            v_iou, v_cont, best_bbox, best_name = best_item_overlap(hbbox, item_detections)
            touching = max(v_iou, v_cont * 0.85) >= OVERLAP_THRESHOLD

            # 손 색상
            if grabbing and touching:
                hcol = (0, 210, 100)
            elif open_h and touching:
                hcol = (0, 165, 255)
            elif touching:
                hcol = (0, 200, 255)
            else:
                hcol = base_col

            draw_hand(frame, landmarks, fw, fh, hcol)
            cv2.rectangle(frame, (hbbox[0],hbbox[1]), (hbbox[2],hbbox[3]), hcol, 2)

            # 집기 타입 디버그 표시
            grip_type = ""
            if is_pinch_grip(landmarks):
                grip_type = "pinch"
            elif is_curl_grip(landmarks):
                grip_type = "curl"
            label = f"ID:{owner_id}({side})" if owner_id else f"?({side})"
            if grip_type and touching:
                label += f"[{grip_type}]"
            cv2.putText(frame, label, (hbbox[0], hbbox[1]-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, hcol, 2)

            if touching:
                cv2.putText(frame, f"IoU:{v_iou:.0%} cov:{v_cont:.0%}",
                            (hbbox[0], hbbox[3]+18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,210,0), 1)

            if grabbing and touching:
                cv2.rectangle(frame,
                              (hbbox[0]-4, hbbox[1]-4),
                              (hbbox[2]+4, hbbox[3]+4),
                              (0,210,100), 3)
                cv2.putText(frame, f"GRAB [{best_name}]",
                            (hbbox[0], hbbox[1]-26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,210,100), 2)

            if open_h and touching:
                cv2.putText(frame, "RELEASE!",
                            (hbbox[0], hbbox[1]-26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,165,255), 2)

            if owner_id and owner_id not in raw_frame_hand:
                raw_frame_hand[owner_id] = (touching, grabbing, open_h,
                                            best_name, best_bbox, hbbox)

    # ══ STEP 4. [v4] 손 메모리 버퍼 적용 후 상태 머신 ══════════
    frame_hand: dict[int, tuple] = {}
    for pid in tracked_persons:
        if pid in raw_frame_hand:
            result = update_hand_memory(pid, detected=True, data=raw_frame_hand[pid])
        else:
            result = update_hand_memory(pid, detected=False, data=None)
        if result is not None:
            frame_hand[pid] = result

    for pid in list(tracked_persons.keys()):
        if pid in frame_hand:
            touching, grabbing, open_h, item_name, item_bbox, hbbox = frame_hand[pid]
        else:
            touching, grabbing, open_h = False, False, False
            item_name, item_bbox, hbbox = None, None, None

        state, p_cnt, r_cnt = update_state(
            pid, touching, grabbing, open_h,
            item_name, item_bbox, hbbox, now,
        )

        held = holding_item.get(pid) or pick_item_buf.get(pid, "")
        if hbbox and state != "idle" and held:
            total_cnt = PICK_FRAMES if state == "picking" else RELEASE_FRAMES
            counter   = p_cnt if state == "picking" else r_cnt
            draw_state_bar(frame, pid, state, counter, total_cnt,
                           hbbox, held, pid_color(pid))

        # ── user zone 진입 → 장바구니 담기 ──────────────────────
        if state == "holding" and pid in holding_item:
            pbbox = tracked_persons.get(pid)
            currently_in_uzone = in_user_zone(pbbox) if pbbox else False

            was_in = person_was_in_uzone.get(pid, False)

            if currently_in_uzone and not was_in:
                # user zone 진입 순간 → 장바구니 담기
                if not person_cart_added.get(pid, False):
                    cart_add(pid, holding_item[pid])
                    person_cart_added[pid] = True
                    print(f"[USER ZONE 진입] 고객 {pid} → {holding_item[pid]} 장바구니 담김")

            person_was_in_uzone[pid] = currently_in_uzone

    # ══ STEP 5. user zone 이탈 → 결제 ════════════════════════════
    for pid in list(holding_item.keys()):
        pbbox = tracked_persons.get(pid)

        # 카메라에서 사라진 경우
        if pbbox is None:
            if person_cart_added.get(pid, False):
                cart_auto_checkout(pid)
            holding_item.pop(pid, None)
            person_state[pid] = "idle"
            person_was_in_uzone.pop(pid, None)
            person_cart_added.pop(pid, None)
            continue

        currently_in_uzone = in_user_zone(pbbox)
        was_in = person_was_in_uzone.get(pid, False)

        if was_in and not currently_in_uzone:
            # user zone 이탈 순간 → 결제
            if person_cart_added.get(pid, False):
                cart_auto_checkout(pid)
                print(f"[USER ZONE 이탈] 고객 {pid} → 결제 완료")
                cv2.putText(frame, f"CHECKOUT! ID:{pid}",
                            (fw//2-140, fh//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,180), 3)
            holding_item.pop(pid, None)
            person_state[pid] = "idle"
            person_was_in_uzone.pop(pid, None)
            person_cart_added.pop(pid, None)

        # fallback: user_zone 미설정 시 기존 edge 방식 유지
        elif not user_zone and in_checkout_edge(pbbox, fw, fh):
            cart_add(pid, holding_item[pid])
            cart_auto_checkout(pid)
            holding_item.pop(pid, None)
            person_state[pid] = "idle"
            cv2.putText(frame, f"AUTO CHECKOUT ID:{pid}",
                        (fw//2-140, fh//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,180), 3)

    # ══ STEP 6. HUD ══════════════════════════════════════════════
    fps = 1.0 / (now - prev_time + 1e-9)
    prev_time   = now
    total_items = sum(len(v) for v in person_carts.values())

    cv2.putText(frame, f"FPS: {fps:.1f}  [{DEVICE.upper()}]",
                (12,34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(frame, f"Customers : {len(tracked_persons)}",
                (12,62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
    cv2.putText(frame, f"Items det : {len(item_detections)}",
                (12,88), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
    cv2.putText(frame, f"Cart Total: {total_items}",
                (12,114), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80,180,255), 2)
    cv2.putText(frame, "s:매대설정  d:얼굴존  ESC:취소  q:종료",
                (12,140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

    if setting_zone == "shelf":
        cv2.putText(frame, "드래그하여 매대 영역 설정",
                    (fw//2-150, fh//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,0,255), 2)

    # ══ STEP 7. 실시간 집기 상태 전송 ═══════════════════════════
    if frame_count % ITEM_DETECT_EVERY == 0:
        payload: dict = {}
        for pid in tracked_persons:
            st = person_state[pid]
            hi = holding_item.get(pid) or pick_item_buf.get(pid)
            if st != "idle" and hi:
                cnt = pick_counter[pid] if st == "picking" else release_counter[pid]
                tot = PICK_FRAMES if st == "picking" else RELEASE_FRAMES
                payload[str(pid)] = {"item": hi, "stage": st,
                                     "progress": cnt, "total": tot}
        if payload:
            _send_picking_api(payload)

    cv2.imshow("Express Checkout System MVP", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        setting_zone = "shelf"
        print("매대 영역을 드래그해서 설정하세요")
    elif key == ord("u"):
        setting_zone = "user"
        print("사용자 존을 드래그해서 설정하세요")
    elif key == ord("d"):
        debug_face_zones = not debug_face_zones
        print(f"얼굴 배제 영역 디버그: {'ON' if debug_face_zones else 'OFF'}")
    elif key == 27:
        if setting_zone:
            setting_zone = None
            zone_start   = None
            print("영역 설정 취소")
        elif user_zone:
            user_zone = None
            print("사용자 존 삭제")
        elif shelf_zone:
            shelf_zone = None
            print("매대 영역 삭제")

# ══════════════════════════════════════════════════════════════════
# 종료
# ══════════════════════════════════════════════════════════════════
hands.close()
cap.release()
cv2.destroyAllWindows()
print("시스템 종료.")
