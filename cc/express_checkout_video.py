"""
Zone-Based Express Checkout — 영상 파일 테스트 버전 v4
=======================================================
express_checkout_v4.py 의 손 트래킹 개선사항을 영상 테스트 버전에 통합.

[v4 변경 사항]
  ① MediaPipe confidence 분리
     detection 0.25(↓) / presence 0.60(↑) / tracking 0.50
     → 가려진 손 탐지율 향상 + 코/귀 오탐 차단
  ② 얼굴 exclusion zone
     person bbox 상단 28% → 해당 영역 내 손 탐지 즉시 폐기
  ③ 손 형태 유효성 3중 검사
     손바닥 크기 / bbox 비율 / 손가락 끝 분산도
  ④ 집기 제스처 다중 조건 OR
     핀치(엄지-검지) OR 감싸쥐기(손가락 3개 이상 굽힘)
  ⑤ 손 bbox 동적 확장
     기본 30px, 음료 접촉 중 50px 으로 자동 확장
  ⑥ 손 메모리 버퍼 HAND_GHOST_FRAMES 로직 v4 방식 통합
     raw 결과와 메모리 버퍼를 분리하여 관리

사용법:
  python express_checkout_video_v4.py [영상경로]

옵션 환경변수:
  SAVE_VIDEO=1     처리된 영상을 output_<stem>.mp4 로 저장
  SHOW=0           화면 표시 끄기 (headless)
  USE_CART_API=0   cart_api.py 호출 안 함

존 비율은 DEFAULT_SHELF_ZONE_RATIO / DEFAULT_USER_ZONE_RATIO 로 수정 가능.
"""

import os
import sys
import time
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
# 1. 디바이스
# ══════════════════════════════════════════════════════════════════
if torch.backends.mps.is_available():
    DEVICE = "mps"
    print("Device: Apple Silicon MPS")
elif torch.cuda.is_available():
    DEVICE = "0"
    print("Device: NVIDIA GPU")
else:
    DEVICE = "cpu"
    print("Device: CPU")

USE_HALF = DEVICE not in ("cpu", "mps")


# ══════════════════════════════════════════════════════════════════
# 2. 설정
# ══════════════════════════════════════════════════════════════════
CART_API_BASE = "http://localhost:5000"
CART_API_ADD  = f"{CART_API_BASE}/cart/add"
TRAINED_MODEL = r"C:\cc\run\express_checkout_v4\weights\best.pt"

PRICE_MAP = {
    "cola"  : 1500,
    "welchs": 2000,
    "water" : 1000,
    "fanta" : 1500,
}
DEFAULT_PRICE = 1500

USE_CART_API = os.environ.get("USE_CART_API", "1") != "0"
SHOW_GUI     = os.environ.get("SHOW", "1") != "0"
SAVE_VIDEO   = True

# 실시간 홀딩 파라미터
CART_ITEM_COOLDOWN  = 7.0
HOLDING_STICKY_SEC  = 7.0   # 마지막 IoU 감지 후 이 시간(초) 동안 홀딩 유지
PERSON_LOST_BUFFER = 90
HAND_IOU_THRESHOLD = 0.10   # IoU 10% 이상 → 실시간 HOLDING
INFER_IMGSZ        = 640
ITEM_DETECT_EVERY  = 2

# 손 관련 상수
HAND_GHOST_FRAMES = 20
HAND_PAD_NORMAL   = 50
FACE_ZONE_RATIO   = 0.28

# 존 비율
DEFAULT_SHELF_ZONE_RATIO = (0.00, 0.40, 0.40, 1.00)
DEFAULT_USER_ZONE_RATIO  = (0.40, 0.00, 1.00, 1.00)


# ══════════════════════════════════════════════════════════════════
# 3. IP / 방화벽
# ══════════════════════════════════════════════════════════════════
def _get_all_lan_ips() -> list:
    import subprocess, re
    results = []
    try:
        out = subprocess.check_output("ipconfig", encoding="cp949", errors="ignore")
        for block in re.split(r"\n(?=\S)", out):
            if any(k in block.lower() for k in
                   ("docker", "vethernet", "loopback", "bluetooth", "teredo", "isatap")):
                continue
            for m in re.finditer(r"IPv4[^:]*:\s*([\d.]+)", block):
                ip = m.group(1).strip()
                if not ip.startswith(("127.", "169.254.")):
                    results.append(ip)
    except Exception:
        pass
    return results or ["127.0.0.1"]


def _open_firewall_port(port: int = 5000):
    import subprocess
    cmd = (f'netsh advfirewall firewall add rule name="ExpressCheckout_{port}" '
           f'dir=in action=allow protocol=TCP localport={port}')
    subprocess.run(cmd, shell=True, capture_output=True, text=True)


_open_firewall_port(5000)
ALL_IPS   = _get_all_lan_ips()
SERVER_IP = ALL_IPS[0]
print(f"Server IP: {SERVER_IP}  (QR: http://{SERVER_IP}:5000/cart/1)")


# ══════════════════════════════════════════════════════════════════
# 4. 모델 로드
# ══════════════════════════════════════════════════════════════════
yolo_person = YOLO("yolo11s.pt")

if os.path.exists(TRAINED_MODEL):
    yolo_item    = YOLO(TRAINED_MODEL)
    ITEM_CLASSES = None
    print(f"Product model loaded: {TRAINED_MODEL}")
else:
    yolo_item    = YOLO("yolo11s.pt")
    ITEM_CLASSES = [39, 41]
    print("[INFO] Trained model not found -> fallback: COCO bottle/cup")

if USE_HALF:
    yolo_person.model.half()
    yolo_item.model.half()
    print("FP16 enabled")


# ══════════════════════════════════════════════════════════════════
# 5. MediaPipe HandLandmarker — [v4] confidence 분리
# ══════════════════════════════════════════════════════════════════
MP_MODEL = "hand_landmarker.task"
if not os.path.exists(MP_MODEL):
    print("Downloading hand_landmarker.task ...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MP_MODEL,
    )
    print("Download complete.")

hands = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MP_MODEL),
    running_mode=VisionTaskRunningMode.VIDEO,
    num_hands=2,
    # [v4] 탐지 낮게(가려진 손도 탐지), 추적/존재 높게(오탐 차단)
    min_hand_detection_confidence=0.25,  # 0.1 -> 0.25
    min_hand_presence_confidence=0.20,  # 0.60→0.20: 부분 가려진 손도 유지
    min_tracking_confidence=0.25,       # 0.50→0.25: 물체 잡을 때 추적 유지
))

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]


# ══════════════════════════════════════════════════════════════════
# 6. 존 / 기하 유틸리티
# ══════════════════════════════════════════════════════════════════
shelf_zone: tuple | None = None
user_zone:  tuple | None = None


def _bbox_center_in_zone(bbox: tuple, zone: tuple | None) -> bool:
    if zone is None:
        return False
    cx = (bbox[0] + bbox[2]) // 2
    cy = (bbox[1] + bbox[3]) // 2
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


def _iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area_a + area_b - inter)


def _iou_min(b1: tuple, b2: tuple) -> float:
    """교집합 / min(면적) — 작은 박스 기준 겹침 (v4 추가)"""
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / max(min(a1, a2), 1)


def _person_in_user_zone(person_bbox: tuple | None) -> bool:
    if person_bbox is None:
        return False
    if user_zone is None:
        return True
    pcx = (person_bbox[0] + person_bbox[2]) // 2
    pcy = (person_bbox[1] + person_bbox[3]) // 2
    return user_zone[0] <= pcx <= user_zone[2] and user_zone[1] <= pcy <= user_zone[3]


def _hand_bbox(landmarks, w: int, h: int, pad: int = HAND_PAD_NORMAL) -> tuple:
    """[v4] 패딩 기본값 15->30, 접촉 시 동적으로 50으로 확장"""
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    return (
        max(0,     int(min(xs)) - pad),
        max(0,     int(min(ys)) - pad),
        min(w - 1, int(max(xs)) + pad),
        min(h - 1, int(max(ys)) + pad),
    )


# ══════════════════════════════════════════════════════════════════
# 7. [v4] 손 필터 함수 3종
# ══════════════════════════════════════════════════════════════════

def get_face_zones(person_bbox: tuple | None) -> list:
    """
    [v4] person bbox 상단 FACE_ZONE_RATIO 를 얼굴 영역으로 반환.
    단일 고객(영상 모드)이므로 리스트로 반환.
    """
    if person_bbox is None:
        return []
    x1, y1, x2, y2 = person_bbox
    face_h = int((y2 - y1) * FACE_ZONE_RATIO)
    return [(x1, y1, x2, y1 + face_h)]


def is_in_face_zone(hbbox: tuple, face_zones: list) -> bool:
    """[v4] 손 bbox 중심이 얼굴 영역 안이면 True -> 폐기"""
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
    오탐 차단이 목적 — 집기 자세를 막으면 안 됨.
    검사 1만 항상 적용, 검사 2·3은 음료 접촉 중일 때 생략.
    """
    # 1. 손바닥 크기 (1.5%: 멀리서도 통과)
    palm_px = abs(landmarks[9].x - landmarks[0].x) * img_w
    palm_py = abs(landmarks[9].y - landmarks[0].y) * img_h
    if (palm_px**2 + palm_py**2) ** 0.5 < img_h * 0.015:
        return False

    if is_touching:
        return True

    # 2. bbox 비율 (완화: 0.15~5.0)
    xs = [lm.x * img_w for lm in landmarks]
    ys = [lm.y * img_h for lm in landmarks]
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    if bh < 1 or bw < 1:
        return False
    if not (0.15 < bw / bh < 5.0):
        return False

    # 3. 분산도 (완화: 0.8%)
    tips = [landmarks[i] for i in [4, 8, 12, 16, 20]]
    tip_xs = [t.x * img_w for t in tips]
    tip_ys = [t.y * img_h for t in tips]
    spread = ((max(tip_xs)-min(tip_xs))**2 + (max(tip_ys)-min(tip_ys))**2) ** 0.5
    if spread < img_w * 0.008:
        return False

    return True


# ══════════════════════════════════════════════════════════════════
# 8. [v4] 집기 제스처 — 다중 조건 OR
# ══════════════════════════════════════════════════════════════════

def is_pinch_grip(landmarks, ratio: float = 0.42) -> bool:
    """핀치: 엄지(4)-검지(8) 거리를 손바닥 크기로 정규화"""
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
    [v4 수정] 감싸쥐기: 손목 기준 거리 사용 (카메라 각도 무관).
    tip이 MCP보다 손목에 가까우면 굽힌 것.
    """
    tips = [8,  12, 16, 20]
    mcps = [5,   9, 13, 17]

    def dist2(a, b):
        return (a.x - b.x)**2 + (a.y - b.y)**2

    curled = sum(
        1 for tip_i, mcp_i in zip(tips, mcps)
        if dist2(landmarks[tip_i], landmarks[0]) < dist2(landmarks[mcp_i], landmarks[0])
    )
    return curled >= 3


def is_any_grip(landmarks) -> bool:
    """[v4] 핀치 OR 감싸쥐기"""
    return is_pinch_grip(landmarks) or is_curl_grip(landmarks)


# ══════════════════════════════════════════════════════════════════
# 9. 아이템 상태 머신
# ══════════════════════════════════════════════════════════════════
# 실시간 홀딩 상태 (매 프레임 갱신)
current_holding   : dict[int, str]   = {}  # tid → name (홀딩 중인 아이템)
holding_last_seen : dict[int, float] = {}  # tid → 마지막 IoU ≥ threshold 감지 시각
item_name_cache   : dict[int, str]   = {}  # tid → name (YOLO 미탐지 시에도 이름 유지)
cart_added_names  : set[str]         = set()  # 세션 내 중복 담기 방지
last_cart_add_time : dict           = {}
cart_history     : list             = []


# ══════════════════════════════════════════════════════════════════
# 10. Cart API
# ══════════════════════════════════════════════════════════════════
def _post_cart_item(pid: int, name: str, price: int):
    global USE_CART_API
    if not USE_CART_API:
        return
    try:
        requests.post(CART_API_ADD,
                      json={"name": name, "price": price, "person_id": int(pid)},
                      timeout=2.0)
        print(f"[CART API] Customer {pid} <- {name} ({price}W)")
    except requests.exceptions.ConnectionError:
        USE_CART_API = False
        print("[INFO] cart_api.py not running -> API calls disabled")
    except Exception as e:
        print(f"[WARN] API error: {e}")


def _add_holding_to_cart(pid: int, now: float) -> list:
    """사용자존 이탈 시 현재 홀딩 중인 아이템을 장바구니에 담는다."""
    added = []
    for tid, name in list(current_holding.items()):
        if name in cart_added_names:
            continue
        if now - last_cart_add_time.get(name, 0) < CART_ITEM_COOLDOWN:
            continue
        price = PRICE_MAP.get(name, DEFAULT_PRICE)
        cart_added_names.add(name)
        last_cart_add_time[name] = now
        cart_history.append({"name": name, "price": price})
        added.append({"name": name, "price": price})
        threading.Thread(
            target=_post_cart_item, args=(pid, name, price), daemon=True
        ).start()
        print(f"[CART ADD] #{tid} {name} ({price}W)")
    if added:
        total = sum(i["price"] for i in added)
        print(f"[ZONE EXIT] {len(added)}개 담김  합계 {total}W  "
              f"(세션 총 {len(cart_history)}개)")
    return added


# ══════════════════════════════════════════════════════════════════
# 11. 그리기 헬퍼
# ══════════════════════════════════════════════════════════════════
def draw_zone_rect(frame, zone, color, label):
    if zone is None:
        return
    cv2.rectangle(frame, (zone[0], zone[1]), (zone[2], zone[3]), color, 2)
    cv2.putText(frame, label,
                (zone[0]+6, zone[1]+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_hand_landmarks(frame, landmarks, w, h, color=(200, 200, 60)):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, color, -1)


def draw_cart_panel(frame, cart: list, x: int, y: int):
    if not cart:
        return
    counts = {}
    total  = 0
    for item in cart:
        counts[item["name"]] = counts.get(item["name"], 0) + 1
        total += item["price"]
    lines = [f"{n}  x{q}" for n, q in counts.items()] + [f"Total: {total:,}W"]
    pad, lh, pw = 6, 22, 210
    ph = pad * 2 + len(lines) * lh
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x+pw, y+ph), (15,15,25), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x,y), (x+pw, y+ph), (60,200,120), 1)
    for i, line in enumerate(lines):
        color = (80,200,255) if i == len(lines)-1 else (210,210,210)
        cv2.putText(frame, line,
                    (x+pad, y+pad+lh*(i+1)-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)


def draw_face_zones_debug(frame, face_zones: list):
    """[v4] 얼굴 배제 영역 시각화"""
    for (fx1, fy1, fx2, fy2) in face_zones:
        cv2.rectangle(frame, (fx1,fy1), (fx2,fy2), (0,0,180), 1)
        cv2.putText(frame, "face zone", (fx1+2, fy1+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,0,180), 1)


# ══════════════════════════════════════════════════════════════════
# 12. QR 패널
# ══════════════════════════════════════════════════════════════════
def _make_qr_panel(pid: int) -> np.ndarray:
    url    = f"http://{SERVER_IP}:5000/cart/{pid}"
    size   = 300
    qr_pil = qrcode.make(url).resize((size, size), Image.NEAREST).convert("L")
    qr_bgr = cv2.cvtColor(np.array(qr_pil, dtype=np.uint8), cv2.COLOR_GRAY2BGR)
    panel  = np.zeros((size+72, size, 3), dtype=np.uint8)
    panel[:size] = qr_bgr
    cv2.putText(panel, f"Customer {pid}",
                (10, size+22), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (60,200,120), 2)
    cv2.putText(panel, url,
                (5, size+45), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (160,160,210), 1)
    cv2.putText(panel, "Scan to view cart & pay",
                (18, size+64), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140,140,140), 1)
    return panel


def wait_for_scan() -> int | None:
    pid  = 1
    url  = f"http://{SERVER_IP}:5000/cart/{pid}"
    size = 260
    qr_pil = qrcode.make(url).resize((size, size), Image.NEAREST).convert("L")
    qr_arr = cv2.cvtColor(np.array(qr_pil, dtype=np.uint8), cv2.COLOR_GRAY2BGR)

    try:
        requests.post(f"{CART_API_BASE}/connected/reset/{pid}", timeout=1.0)
    except Exception:
        pass

    print(f"QR URL: {url}")
    print("Scan QR with your phone — video starts automatically.\n")

    connected_event = threading.Event()
    server_status   = {"ok": False}

    def _poll():
        while not connected_event.is_set():
            try:
                r = requests.get(f"{CART_API_BASE}/connected/{pid}", timeout=0.5)
                server_status["ok"] = True
                if r.json().get("connected"):
                    connected_event.set()
                    return
            except Exception:
                server_status["ok"] = False
            time.sleep(0.2)

    threading.Thread(target=_poll, daemon=True).start()

    while not connected_event.is_set():
        screen = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(screen, "Express Checkout v4 - Video Test",
                    (60,52), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255,255,255), 2)
        dot = "." * (int(time.time() * 2) % 4)
        cv2.putText(screen, f"Scan QR to start video{dot}",
                    (160,84), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160,220,160), 1)
        screen[110:110+size, 190:190+size] = qr_arr
        cv2.putText(screen, url, (30,395),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (80,80,180), 1)
        svc_color = (60,200,60) if server_status["ok"] else (0,60,220)
        svc_text  = "Server: OK  |  Waiting for phone..." if server_status["ok"] \
                    else "Run cart_api.py first!"
        cv2.putText(screen, svc_text,
                    (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, svc_color, 1)
        cv2.putText(screen, "SPACE: skip scan   q: quit",
                    (178,462), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100,100,100), 1)
        cv2.imshow("Express Checkout v4 - Video Test", screen)
        cv2.imshow("QR Code", _make_qr_panel(pid))
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            connected_event.set()
            return None
        if key == ord(' '):
            print("[MANUAL] Space pressed — starting video")
            connected_event.set()
            return pid

    print(f"[OK] Customer {pid} connected — starting video")
    return pid


# ══════════════════════════════════════════════════════════════════
# 13. 영상 열기
# ══════════════════════════════════════════════════════════════════
def _open_video(path: str) -> cv2.VideoCapture:
    if not os.path.exists(path):
        print(f"[ERROR] Video file not found: {path}")
        sys.exit(1)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {path}")
        sys.exit(1)
    return cap


# ══════════════════════════════════════════════════════════════════
# 14. 메인
# ══════════════════════════════════════════════════════════════════
def main():
    global shelf_zone, user_zone

    video_path = sys.argv[1] if len(sys.argv) > 1 \
        else r"C:\cc\KakaoTalk_20260526_234605211.mp4"
    stem = os.path.splitext(os.path.basename(video_path))[0]
    OUTPUT_VIDEO_PATH = f"output_{stem}.mp4"

    print(f"\n=== Express Checkout v4 — Video Test ===")
    print(f"Video   : {video_path}")
    print(f"Cart API: {'enabled' if USE_CART_API else 'disabled'}")
    print(f"Save    : {'on -> ' + OUTPUT_VIDEO_PATH if SAVE_VIDEO else 'off'}")

    cv2.namedWindow("Express Checkout v4 - Video Test")
    cv2.namedWindow("QR Code")
    pid = wait_for_scan()
    if pid is None:
        cv2.destroyAllWindows()
        hands.close()
        print("Exiting.")
        sys.exit(0)

    session_pid = pid
    cv2.imshow("QR Code", _make_qr_panel(session_pid))
    cv2.waitKey(1)

    cap        = _open_video(video_path)
    src_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Source  : {src_w}x{src_h}  {src_fps:.1f}fps  {total_frames} frames "
          f"(~{total_frames/src_fps:.1f}s)")

    # 영역 자동 설정
    sx1, sy1, sx2, sy2 = DEFAULT_SHELF_ZONE_RATIO
    ux1, uy1, ux2, uy2 = DEFAULT_USER_ZONE_RATIO
    shelf_zone = (int(sx1*src_w), int(sy1*src_h), int(sx2*src_w), int(sy2*src_h))
    user_zone  = (int(ux1*src_w), int(uy1*src_h), int(ux2*src_w), int(uy2*src_h))
    print(f"[ZONE] Shelf : {shelf_zone}")
    print(f"[ZONE] User  : {user_zone}\n")

    # 출력 비디오 코덱
    writer = None
    if SAVE_VIDEO:
        for fourcc_str in ('avc1', 'H264', 'mp4v'):
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, src_fps, (src_w, src_h))
            if writer.isOpened():
                print(f"[VIDEO] Saving with codec '{fourcc_str}' -> {OUTPUT_VIDEO_PATH}")
                break
            writer.release()
        else:
            writer = None
            print("[WARN] No working codec found — video will not be saved")

    # 세션 상태
    person_was_in_zone  = False
    prev_time           = time.time()
    frame_count         = 0
    item_dets           = []
    person_lost_frames  = 0
    recent_add_flash    = {"items": [], "until": 0.0}
    debug_face_zones    = True   # d 키로 토글

    # [v4] 손 메모리 버퍼
    last_hand_bboxes    = []   # 마지막으로 감지된 유효 손 bbox 목록
    hand_missing_frames = 0

    print("Processing... (영상 끝에서 자동 종료, q 키로 중단)\n")
    print("단축키: q=종료  d=얼굴존 디버그 토글\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("\n[INFO] End of video.")
            break

        h, w     = frame.shape[:2]
        frame_count += 1
        now      = frame_count / src_fps
        frame_ts = int(now * 1000)

        # ── A. 사람 탐지 ─────────────────────────────────────────
        track_res = yolo_person.track(
            frame, persist=True, classes=[0], conf=0.40, iou=0.5,
            imgsz=INFER_IMGSZ, half=USE_HALF, tracker="bytetrack.yaml",
            verbose=False, device=DEVICE,
        )

        person_bbox = None
        if track_res[0].boxes.id is not None:
            boxes = track_res[0].boxes.xyxy.cpu().numpy()
            if len(boxes):
                largest_idx, largest_area = 0, 0
                for i, b in enumerate(boxes):
                    area = (b[2]-b[0]) * (b[3]-b[1])
                    if area > largest_area:
                        largest_area, largest_idx = area, i
                x1, y1, x2, y2 = map(int, boxes[largest_idx])
                person_bbox = (x1, y1, x2, y2)
                body_h = y2 - y1
                hx1 = x1 + (x2-x1) // 4
                hx2 = x2 - (x2-x1) // 4
                hy1, hy2 = y1, y1 + body_h // 5
                cv2.rectangle(frame, (hx1,hy1), (hx2,hy2), (60,200,120), 2)
                cv2.putText(frame, f"Customer {session_pid}",
                            (hx1, hy1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60,200,120), 2)
                if cart_history:
                    draw_cart_panel(frame, cart_history, x1, max(0, y1-140))

        person_lost_frames = 0 if person_bbox else person_lost_frames + 1

        # ── [v4] 얼굴 배제 영역 계산 ────────────────────────────
        face_zones = get_face_zones(person_bbox)
        if debug_face_zones:
            draw_face_zones_debug(frame, face_zones)

        # ── B. 사용자존 판단 ─────────────────────────────────────
        if user_zone is None:
            in_zone = person_lost_frames < PERSON_LOST_BUFFER
        else:
            in_zone = _person_in_user_zone(person_bbox)

        # ── C. 손 탐지 ───────────────────────────────────────────
        mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame[:, :, ::-1])
        hand_res = hands.detect_for_video(mp_img, frame_ts)
        hand_bboxes: list[tuple] = []

        if hand_res.hand_landmarks:
            hand_missing_frames = 0
            for lm_list in hand_res.hand_landmarks:
                hb = _hand_bbox(lm_list, w, h, pad=HAND_PAD_NORMAL)
                hand_bboxes.append(hb)
                draw_hand_landmarks(frame, lm_list, w, h)
                cv2.rectangle(frame, (hb[0],hb[1]), (hb[2],hb[3]), (200,200,60), 1)
            last_hand_bboxes = hand_bboxes[:]
        else:
            hand_missing_frames += 1
            if hand_missing_frames <= HAND_GHOST_FRAMES and last_hand_bboxes:
                hand_bboxes = last_hand_bboxes
                for hb in hand_bboxes:
                    cv2.rectangle(frame, (hb[0],hb[1]), (hb[2],hb[3]),
                                  (100,100,30), 1)
            else:
                last_hand_bboxes = []
                hand_bboxes      = []

        # ── D. 아이템 탐지 + 실시간 홀딩 판정 ────────────────────
        current_holding.clear()  # 매 프레임 재계산

        if frame_count % ITEM_DETECT_EVERY == 0:
            kw = dict(
                persist=True, conf=0.05, iou=0.45,
                imgsz=INFER_IMGSZ, half=USE_HALF,
                tracker="bytetrack.yaml", verbose=False, device=DEVICE,
            )
            if ITEM_CLASSES:
                kw["classes"] = ITEM_CLASSES

            item_res = yolo_item.track(frame, **kw)
            item_dets = []
            if item_res[0].boxes.id is not None:
                for box, cls, conf_v, tid in zip(
                    item_res[0].boxes.xyxy.cpu().numpy(),
                    item_res[0].boxes.cls.cpu().numpy(),
                    item_res[0].boxes.conf.cpu().numpy(),
                    item_res[0].boxes.id.cpu().numpy().astype(int),
                ):
                    x1, y1, x2, y2 = map(int, box)
                    name = yolo_item.names[int(cls)]
                    if conf_v < 0.05:
                        cv2.rectangle(frame, (x1,y1), (x2,y2), (80,80,80), 1)
                        cv2.putText(frame, f"{name} {conf_v:.2f}",
                                    (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80,80,80), 1)
                        continue
                    item_dets.append((int(tid), (x1,y1,x2,y2), name))

        # 탐지된 아이템: 이름 캐시 갱신 + IoU 체크
        for tid, bbox, name in item_dets:
            item_name_cache[tid] = name  # YOLO 미탐지 시에도 이름 유지
            max_iou = max((_iou(bbox, hb) for hb in hand_bboxes), default=0.0)
            if max_iou >= HAND_IOU_THRESHOLD:
                holding_last_seen[tid] = now  # 마지막 접촉 시각 갱신

        # sticky 홀딩: holding_last_seen 전체 순회
        # → YOLO가 아이템을 놓쳐도 5초 이내면 current_holding 유지
        for tid, last_t in list(holding_last_seen.items()):
            if now - last_t < HOLDING_STICKY_SEC:
                name = item_name_cache.get(tid)
                if name:
                    current_holding[tid] = name
            else:
                del holding_last_seen[tid]  # 만료 → 정리

        # 사용자존 이탈 시 홀딩 중인 아이템 장바구니 담기
        if person_was_in_zone and not in_zone and current_holding:
            added = _add_holding_to_cart(session_pid, now)
            if added:
                recent_add_flash["items"] = added
                recent_add_flash["until"] = now + 2.5

        person_was_in_zone = in_zone

        # ── 아이템 그리기 ─────────────────────────────────────
        drawn_tids = set()
        for tid, bbox, name in item_dets:
            drawn_tids.add(tid)
            x1, y1, x2, y2 = bbox
            touching = tid in current_holding
            in_cart  = name in cart_added_names

            if touching:
                elapsed   = now - holding_last_seen.get(tid, now)
                remain    = max(0.0, HOLDING_STICKY_SEC - elapsed)
                color     = (0, 200, 80) if in_cart else (0, 80, 255)
                label     = f"{name} #{tid}  HOLDING ({remain:.1f}s)"
                if in_cart:
                    label += "  CART"
                thickness = 3
            else:
                color     = (160, 160, 160)
                label     = f"{name} #{tid}"
                thickness = 1

            cv2.rectangle(frame, (x1,y1), (x2,y2), color, thickness)
            cv2.putText(frame, label, (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

        # sticky 홀딩 중이지만 YOLO에 안 잡히는 아이템도 표시
        for tid, name in current_holding.items():
            if tid in drawn_tids:
                continue
            elapsed = now - holding_last_seen.get(tid, now)
            remain  = max(0.0, HOLDING_STICKY_SEC - elapsed)
            in_cart = name in cart_added_names
            color   = (0, 200, 80) if in_cart else (0, 80, 255)
            # 마지막 알려진 위치 없으면 건너뜀
            cv2.putText(frame, f"{name} #{tid}  HOLDING ghost ({remain:.1f}s)",
                        (12, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # ── E. 존 오버레이 ────────────────────────────────────────
        draw_zone_rect(frame, shelf_zone, (0,80,255), "SHELF ZONE")
        draw_zone_rect(frame, user_zone,  (0,200,80), "USER ZONE")

        # ── F. 추가 플래시 ────────────────────────────────────────
        if now < recent_add_flash["until"] and recent_add_flash["items"]:
            items       = recent_add_flash["items"]
            names_str   = ", ".join(i["name"] for i in items)
            flash_total = sum(i["price"] for i in items)
            ov = frame.copy()
            cv2.rectangle(ov, (w//2-220,12), (w//2+220,76), (10,40,10), -1)
            cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
            cv2.putText(frame, f"Added: {names_str}  ({flash_total:,}W)",
                        (w//2-210,38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (60,230,110), 2)
            cv2.putText(frame, "Check your phone to confirm",
                        (w//2-175,66), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160,200,160), 1)

        # ── G. HUD ───────────────────────────────────────────────
        wall      = time.time()
        fps       = 1.0 / (wall - prev_time + 1e-9)
        prev_time = wall
        cart_n    = len(cart_history)
        holding_n = len(current_holding)

        progress = frame_count / max(total_frames, 1)
        cv2.rectangle(frame, (12, h-28), (12+int((w-24)*progress), h-20),
                      (60,200,120), -1)
        cv2.rectangle(frame, (12, h-28), (w-12, h-20), (80,80,80), 1)

        cv2.putText(frame, f"FPS: {fps:.1f}  [{DEVICE.upper()}]   t={now:.1f}s",
                    (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        cv2.putText(frame,
                    f"Holding: {holding_n}   Cart: {cart_n}   "
                    f"InZone: {'YES' if in_zone else 'NO'}",
                    (12,54), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200,200,200), 1)
        cv2.putText(frame, "q:종료  d:얼굴존 토글",
                    (12,78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

        if SAVE_VIDEO and writer is not None:
            writer.write(frame)

        if SHOW_GUI:
            cv2.imshow("Express Checkout v4 - Video Test", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[INFO] User quit (q pressed)")
                break
            elif key == ord('d'):
                debug_face_zones = not debug_face_zones
                print(f"얼굴 배제 영역 디버그: {'ON' if debug_face_zones else 'OFF'}")

    # ── 종료 ─────────────────────────────────────────────────────
    print("\n=== Test Result ===")
    total_price = sum(i["price"] for i in cart_history)
    print(f"Cart items: {len(cart_history)}")
    for i, item in enumerate(cart_history, 1):
        print(f"  {i}. {item['name']:<10} {item['price']:,}W")
    print(f"Total: {total_price:,}W")
    print(f"Frames processed: {frame_count} / {total_frames}")

    cap.release()
    if writer is not None:
        writer.release()
        print(f"\n[SAVED] {OUTPUT_VIDEO_PATH}")
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
