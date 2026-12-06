"""
Hand-Tracking mit der Webcam.

Erkennt automatisch bis zu 2 Hände im Kamerabild und zeichnet das
"Skelett" (21 Gelenkpunkte + Verbindungslinien) ein.

Start:   python hand_tracking.py
Beenden: Taste "q" oder ESC
"""

import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Welche der 21 Punkte mit einer Linie verbunden werden ("Knochen").
# 0 = Handgelenk, 1-4 Daumen, 5-8 Zeigefinger, 9-12 Mittelfinger,
# 13-16 Ringfinger, 17-20 kleiner Finger
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Daumen
    (0, 5), (5, 6), (6, 7), (7, 8),          # Zeigefinger
    (5, 9), (9, 10), (10, 11), (11, 12),     # Mittelfinger
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ringfinger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # kleiner Finger + Handfläche
]

LINE_COLOR = (0, 255, 0)     # Grün (OpenCV nutzt BGR)
POINT_COLOR = (0, 0, 255)    # Rot


def ensure_model():
    """Lädt das Handerkennungs-Modell (~7,5 MB) beim ersten Start herunter."""
    if not os.path.exists(MODEL_PATH):
        print("Lade Modell herunter ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Fertig:", MODEL_PATH)


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    # Normierte Koordinaten (0..1) in Pixel umrechnen
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], LINE_COLOR, 2)
    for p in points:
        cv2.circle(frame, p, 4, POINT_COLOR, -1)


def main(camera_index=0):
    ensure_model()

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Unter Windows öffnet DirectShow die Webcam deutlich schneller und zuverlässiger
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        raise SystemExit(f"Webcam {camera_index} konnte nicht geöffnet werden.")

    window = "Hand-Tracking (q = Ende)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)  # genau EIN Fenster

    start = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kein Bild von der Webcam.")
                break

            frame = cv2.flip(frame, 1)  # Spiegeln, fühlt sich natürlicher an
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.monotonic() - start) * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            for landmarks in result.hand_landmarks:
                draw_hand(frame, landmarks)

            cv2.putText(frame, f"Haende: {len(result.hand_landmarks)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            # Beenden, wenn das Fenster per X geschlossen wurde
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
