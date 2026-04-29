"""
Real-Time Driver Attention Monitoring
Uses MediaPipe Face Mesh for facial landmark detection.
Detects: Attentive 👀 | Drowsy 😴 | Distracted ↔️
"""

import cv2
import numpy as np
import mediapipe as mp
import time
import math
import threading
import sys
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

# ── Alarm ────────────────────────────────────────────────────────────────────
import winsound
import threading
import time

_alarm_active = False
_alarm_thread = None
_alarm_start_time = None

def _alarm_loop():
    global _alarm_active, _alarm_start_time, alarm_on

    while _alarm_active:
        # Stop after 10 seconds
        if time.time() - _alarm_start_time >= 10:
            _alarm_active = False
            alarm_on = False   # 🔥 IMPORTANT FIX
            break

        winsound.Beep(1000, 200)

        for _ in range(5):
            if not _alarm_active:
                break
            time.sleep(0.05)

def start_alarm():
    global _alarm_active, _alarm_thread, _alarm_start_time
    if not _alarm_active:
        _alarm_active = True
        _alarm_start_time = time.time()
        _alarm_thread = threading.Thread(target=_alarm_loop, daemon=True)
        _alarm_thread.start()

def stop_alarm():
    global _alarm_active, _alarm_start_time
    _alarm_active = False
    _alarm_start_time = None

# ── MediaPipe setup ──────────────────────────────────────────────────────────

base_options = BaseOptions(model_asset_path="face_landmarker.task")

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1
)

FACE_MESH = vision.FaceLandmarker.create_from_options(options)

# MediaPipe 478-landmark indices
# Eyes
LEFT_EYE  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

LEFT_EYE_EAR  = [362, 385, 387, 263, 373, 380]   # P1..P6 for EAR
RIGHT_EYE_EAR = [33,  160, 158, 133, 153, 144]

# Mouth
MOUTH_EAR = [61, 291, 39, 181, 0, 17, 269, 405]  # for MAR

# Head-pose reference points (3-D model)
FACE_3D = np.array([
    [0.0,      0.0,      0.0   ],   # Nose tip
    [0.0,     -330.0,   -65.0  ],   # Chin
    [-225.0,   170.0,  -135.0  ],   # Left eye corner
    [225.0,    170.0,  -135.0  ],   # Right eye corner
    [-150.0,  -150.0,  -125.0  ],   # Left mouth corner
    [150.0,   -150.0,  -125.0  ],   # Right mouth corner
], dtype=np.float64)

FACE_2D_IDX = [1, 152, 263, 33, 287, 57]  # landmark indices for 2D points

# ── EAR / MAR helpers ────────────────────────────────────────────────────────
def _dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def eye_aspect_ratio(lm, indices, w, h):
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]
    A = _dist(pts[1], pts[5])
    B = _dist(pts[2], pts[4])
    C = _dist(pts[0], pts[3])
    return (A + B) / (2.0 * C + 1e-6)

def mouth_aspect_ratio(lm, w, h):
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in MOUTH_EAR]
    A = _dist(pts[2], pts[6])
    B = _dist(pts[3], pts[7])
    C = _dist(pts[0], pts[4])
    return (A + B) / (2.0 * C + 1e-6)

# ── Head-pose ────────────────────────────────────────────────────────────────
def head_pose(lm, w, h):
    pts_2d = np.array(
        [(lm[i].x * w, lm[i].y * h) for i in FACE_2D_IDX], dtype=np.float64
    )
    focal  = w
    cam_mx = np.array([[focal, 0, w/2],
                       [0, focal, h/2],
                       [0,     0,   1]], dtype=np.float64)
    dist   = np.zeros((4,1))
    ok, rvec, tvec = cv2.solvePnP(FACE_3D, pts_2d, cam_mx, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None, None
    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = angles  # degrees
    return pitch, yaw, roll

# ── Thresholds ───────────────────────────────────────────────────────────────
EAR_THRESH       = 0.18   # below → eyes closing
MAR_THRESH       = 0.60   # above → mouth open (yawn)
EAR_CONSEC_SECS  = 1.8    # seconds eyes must be closed → drowsy
YAW_THRESH       = 25     # degrees left/right → distracted
PITCH_THRESH     = 20     # degrees up/down → distracted
DISTRACT_SECS    = 1.5    # seconds off-road → distracted

# ── State ────────────────────────────────────────────────────────────────────
ear_close_start   = None
distract_start    = None
current_state     = "ATTENTIVE"
alarm_on          = False

# ── Drawing helpers ──────────────────────────────────────────────────────────
COLORS = {
    "ATTENTIVE":  (0, 220, 120),
    "DROWSY":     (0, 120, 255),
    "DISTRACTED": (0, 60, 255),
}

def draw_eye_contour(frame, lm, indices, w, h, color):
    pts = np.array([(int(lm[i].x*w), int(lm[i].y*h)) for i in indices], np.int32)
    cv2.polylines(frame, [pts], True, color, 1, cv2.LINE_AA)

def draw_hud(frame, state, ear_l, ear_r, mar, pitch, yaw, roll, alarm):
    h, w = frame.shape[:2]
    color = COLORS[state]

    # Top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 56), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    emoji = {"ATTENTIVE":"👀 ATTENTIVE", "DROWSY":"😴 DROWSY", "DISTRACTED":"↔️ DISTRACTED"}[state]
    cv2.putText(frame, emoji, (14, 38), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA)

    if alarm:
        bang = int(time.time() * 4) % 2
        if bang:
            cv2.rectangle(frame, (0,0), (w, h), (0,0,255), 6)
        cv2.putText(frame, "⚠ ALARM", (w-185, 38), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,50,255), 2, cv2.LINE_AA)

    # Side panel
    panel_x = w - 230
    cv2.rectangle(frame, (panel_x-8, 65), (w, 250), (10,10,20), -1)
    cv2.addWeighted(frame, 1, frame, 0, 0, frame)

    def metric(label, val, y, hi_bad=True, thresh=None):
        c = (180,180,180)
        if thresh is not None:
            c = (0,60,255) if (val>thresh if hi_bad else val<thresh) else (0,200,120)
        cv2.putText(frame, f"{label}: {val:.2f}", (panel_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)

    cv2.putText(frame, "METRICS", (panel_x, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120,120,120), 1, cv2.LINE_AA)
    metric("EAR-L",  ear_l,  105, hi_bad=False, thresh=EAR_THRESH)
    metric("EAR-R",  ear_r,  125, hi_bad=False, thresh=EAR_THRESH)
    metric("MAR",    mar,    145, hi_bad=True,  thresh=MAR_THRESH)
    if pitch is not None:
        metric("Pitch",  pitch,  170, hi_bad=True,  thresh=PITCH_THRESH)
        metric("Yaw",    yaw,    190, hi_bad=True,  thresh=YAW_THRESH)


# ── Main loop ────────────────────────────────────────────────────────────────
def run():
    global ear_close_start, distract_start, current_state, alarm_on

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌  Could not open webcam. Connect a camera and retry.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("🚗  Driver Attention Monitor running — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        res = FACE_MESH.detect(mp_image)

        now = time.time()
        ear_l = ear_r = mar = 0.0
        pitch = yaw = roll = None

        if res.face_landmarks:
            lm = res.face_landmarks[0]  

            # ── Eye contours
            draw_eye_contour(frame, lm, LEFT_EYE,  w, h, (80,220,255))
            draw_eye_contour(frame, lm, RIGHT_EYE, w, h, (80,220,255))

            # ── EAR
            ear_l = eye_aspect_ratio(lm, LEFT_EYE_EAR,  w, h)
            ear_r = eye_aspect_ratio(lm, RIGHT_EYE_EAR, w, h)
            ear   = (ear_l + ear_r) / 2.0

            # ── MAR
            mar = mouth_aspect_ratio(lm, w, h)

            # ── Head pose
            pitch, yaw, roll = head_pose(lm, w, h)

            # ── State machine ─────────────────────────────────────────────
            eyes_closed = ear < EAR_THRESH - 0.01
            head_off     = (pitch is not None) and (abs(yaw) > YAW_THRESH or abs(pitch) > PITCH_THRESH)
            yawning      = mar > MAR_THRESH

            # Drowsiness: eyes closed long enough OR yawning
            if eyes_closed:
                if ear_close_start is None:
                    ear_close_start = now

                elapsed = now - ear_close_start
                if elapsed >= EAR_CONSEC_SECS:
                    current_state = "DROWSY"

            else:
                ear_close_start = None

                # 🔥 immediately recover state
                if current_state == "DROWSY":
                    current_state = "ATTENTIVE"

            # Distraction: head turned long enough
            if head_off:
                if distract_start is None:
                    distract_start = now
                elapsed = now - distract_start
                if elapsed >= DISTRACT_SECS:
                    if current_state != "DROWSY":  # drowsy takes priority
                        current_state = "DISTRACTED"
            else:
                distract_start = None

            # Reset to attentive
            if not eyes_closed and not yawning and not head_off:
                current_state = "ATTENTIVE"

            # ── Alarm ─────────────────────────────────────────────────────
            if current_state in ("DROWSY"):
                if not _alarm_active:   # 🔥 check real alarm state
                    start_alarm()
                    alarm_on = True
            else:
                if alarm_on:
                    stop_alarm()
                    alarm_on = False

        else:
            # No face detected
            cv2.putText(frame, "No face detected", (30, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,100,255), 2)

        draw_hud(frame, current_state, ear_l, ear_r, mar, pitch, yaw, roll, alarm_on)

        cv2.imshow("Driver Attention Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    stop_alarm()
    cap.release()
    cv2.destroyAllWindows()
    print("👋  Monitor stopped.")

if __name__ == "__main__":
    run()