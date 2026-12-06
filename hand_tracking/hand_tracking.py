"""
Hand-Tracking mit der Webcam.

Erkennt automatisch bis zu 2 Hände im Kamerabild und zeichnet das
"Skelett" (21 Gelenkpunkte + Verbindungslinien) ein.

Start:   Doppelklick auf start.bat  (oder: python hand_tracking.py [Kameranummer])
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


BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def find_cameras(max_index=5):
    """Probiert Kamera 0..max_index-1 durch und gibt die zurück, die ein Bild liefern."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, BACKEND)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append((i, frame.shape[1], frame.shape[0]))
        cap.release()
    return found


def choose_camera():
    """Fragt im Terminal, welche Kamera benutzt werden soll (z.B. Camo/iPhone)."""
    if len(sys.argv) > 1:
        return int(sys.argv[1])
    print("Suche Kameras ...")
    cams = find_cameras()
    if not cams:
        raise SystemExit("Keine Kamera gefunden. Läuft Camo Studio und ist das iPhone verbunden?")
    if len(cams) == 1:
        return cams[0][0]
    for i, w, h in cams:
        print(f"  [{i}]  {w}x{h}")
    print("Tipp: Camo/iPhone hat meist die höhere Auflösung. Im Zweifel einfach ausprobieren.")
    while True:
        choice = input("Welche Kamera? Nummer eingeben: ").strip()
        if choice.isdigit() and int(choice) in [c[0] for c in cams]:
            return int(choice)


def main(camera_index=None):
    ensure_model()
    if camera_index is None:
        camera_index = choose_camera()

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(camera_index, BACKEND)
    if not cap.isOpened():
        raise SystemExit(f"Webcam {camera_index} konnte nicht geöffnet werden.")

    window = "Hand-Tracking (q = Ende)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)  # genau EIN Fenster
    cv2.resizeWindow(window, 960, 540)
    cv2.moveWindow(window, 50, 50)               # sichtbar oben links platzieren
    if hasattr(cv2, "WND_PROP_TOPMOST"):
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)  # immer im Vordergrund

    print("Fenster geöffnet. Unten zählt der Bildzähler hoch, solange die Kamera liefert.")
    start = time.monotonic()
    frames = 0
    last_status = 0.0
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

            # Statuszeile im Terminal (1x pro Sekunde)
            frames += 1
            now = time.monotonic()
            if now - last_status >= 1.0:
                print(f"\rBilder: {frames}  |  Haende: {len(result.hand_landmarks)}   ",
                      end="", flush=True)
                last_status = now

            cv2.putText(frame, f"Haende: {len(result.hand_landmarks)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            # Beenden, wenn das Fenster per X geschlossen wurde
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    print("\nBeendet.")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
