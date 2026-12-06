"""
Virtuelle Tastatur auf dem Tisch.

Ablauf:
  1. Kamera schräg auf den Tisch richten, so dass beide Hände gut zu sehen sind.
  2. Beide Hände in Schreibposition auf den Tisch legen (Zeigefinger auf "F" und "J")
     und 2 Sekunden still halten -> die Tastatur legt sich unter deine Finger.
  3. Tippen: Finger kurz anheben und auf den Tisch tippen. Text erscheint oben im Fenster.

Tasten (echte Tastatur, Fenster muss aktiv sein):
  c = Tastatur neu anlegen   x = Text löschen   q / ESC = Ende

Start:   Doppelklick auf start_tastatur.bat  (oder: python keyboard.py [Kameranummer])
"""

import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from hand_tracking import BACKEND, MODEL_PATH, choose_camera, draw_hand, ensure_model

# --- Einstellungen ----------------------------------------------------------
CALIB_SECONDS = 2.0     # so lange müssen die Hände zum Anlegen stillhalten
CALIB_MAX_MOVE = 0.02   # erlaubte Bewegung beim Stillhalten (Anteil der Bildbreite)
PALM_RATIO = 1.25       # echte Handflächen-Länge / -Breite (für die Neigung)

# Tipp-Erkennung (Einheiten: Tastenbreiten bzw. Tastenbreiten pro Sekunde)
TAP_WINDOW = 0.3        # Zeitfenster, in dem die Abwärtsbewegung passieren muss (s)
MIN_AMP = 0.20          # Mindest-Fingerweg nach unten innerhalb des Fensters
V_STOP = 0.4            # Finger gilt als gestoppt (geglättete Geschwindigkeit)
SMOOTH = 0.6            # leichte Glättung der Fingerhöhe (1 = keine)
FINGER_COOLDOWN = 0.25  # Pause pro Finger zwischen zwei Tipps
HAND_COOLDOWN = 0.15    # Pause pro Hand (gegen mitzuckende Nachbarfinger)

# Fingerspitze -> Grundgelenk (Daumen, Zeige-, Mittel-, Ring-, kleiner Finger)
FINGERS = [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)]

# --- Layout (QWERTZ) ----------------------------------------------------------
# Einheiten: 1 = eine Tastenbreite. Zeile 0 = Grundreihe, -1 = oben, +1 = unten.
# Taste "F" hat ihre Mitte bei x = 3.75.
F_CENTER_X = 3.75


class Key:
    def __init__(self, label, char, row, x, width=1.0):
        self.label, self.char, self.row, self.x, self.width = label, char, row, x, width

    @property
    def center(self):
        return self.x + self.width / 2, float(self.row)


def build_layout():
    keys = []
    rows = [
        (-1, 0.0, "QWERTZUIOPÜ"),
        (0, 0.25, "ASDFGHJKLÖÄ"),
        (1, 0.75, "YXCVBNM,.-"),
    ]
    for row, x0, chars in rows:
        for i, ch in enumerate(chars):
            keys.append(Key(display(ch), ch.lower(), row, x0 + i))
    keys.append(Key("<-", "\b", -1, 11.0, 1.5))
    keys.append(Key("Enter", "\n", 0, 11.25, 1.5))
    keys.append(Key("Leertaste", " ", 2, 2.75, 6.0))
    return keys


def display(text):
    """OpenCV kann keine Umlaute zeichnen -> für die Anzeige umschreiben."""
    for a, b in (("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        text = text.replace(a, b)
    return text


KEYS = build_layout()


class Board:
    """Lage der Tastatur im Kamerabild.

    origin: Bildpunkt der Taste F, ex: Richtung "nach rechts" (aus deiner Sicht),
    ey: Richtung "zu dir hin", u: Tastenbreite in Pixeln, k: Stauchung der Reihen
    durch den schrägen Kamerawinkel.
    """

    def __init__(self, origin, ex, ey, u, k):
        self.origin, self.ex, self.ey, self.u, self.k = (np.asarray(origin, float), np.asarray(ex, float),
                                                         np.asarray(ey, float), float(u), float(k))

    def to_img(self, x, y):
        return self.origin + (x - F_CENTER_X) * self.u * self.ex + y * self.u * self.k * self.ey

    def to_kb(self, p):
        d = np.asarray(p, float) - self.origin
        return F_CENTER_X + d @ self.ex / self.u, d @ self.ey / (self.u * self.k)

    def key_at(self, p):
        x, y = self.to_kb(p)
        row = int(round(y))
        for key in KEYS:
            if key.row == row and key.x <= x < key.x + key.width:
                return key
        return None

    def polygon(self, key):
        r = key.row
        corners = [(key.x, r - 0.5), (key.x + key.width, r - 0.5),
                   (key.x + key.width, r + 0.5), (key.x, r + 0.5)]
        return np.array([self.to_img(x, y) for x, y in corners], np.int32)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def calibrate(hand_a, hand_b):
    """Zwei Hände (je 21 Pixelpunkte) in Schreibposition -> Board oder None."""
    hands = [np.asarray(hand_a, float), np.asarray(hand_b, float)]
    # "Zu dir hin" = Richtung Fingeransatz -> Handgelenk, über beide Hände gemittelt
    ey = unit(sum(h[0] - h[9] for h in hands))
    if ey is None:
        return None
    # Das Kamerabild ist gespiegelt, daher liegt "rechts" immer so zu "zu dir hin":
    ex = np.array([-ey[1], ey[0]])
    tips = sorted((h[8] for h in hands), key=lambda p: p @ ex)
    f_tip, j_tip = tips
    u = ((j_tip - f_tip) @ ex) / 3.0           # F -> J sind drei Tastenbreiten
    if u < 5:
        return None
    ratios = [np.linalg.norm(h[0] - h[9]) / max(np.linalg.norm(h[5] - h[17]), 1.0) for h in hands]
    k = float(np.clip(np.mean(ratios) / PALM_RATIO, 0.25, 1.2))
    origin = (f_tip + j_tip) / 2 - 1.5 * u * ex
    return Board(origin, ex, ey, u, k)


class FingerTap:
    """Erkennt einen Tipp: Die Fingerspitze legt innerhalb von TAP_WINDOW Sekunden
    mindestens MIN_AMP nach unten zurück und kommt dann zum Stehen."""

    def __init__(self):
        self.hist = []          # (t, geglättete Höhe)
        self.level = None
        self.last_tap = -1e9

    def update(self, rel, t):
        """rel: Höhe der Fingerspitze relativ zum Grundgelenk (in Tastenbreiten,
        größer = weiter unten im Bild). Gibt den Fingerweg zurück, wenn getippt wurde."""
        self.level = rel if self.level is None else SMOOTH * rel + (1 - SMOOTH) * self.level
        self.hist.append((t, self.level))
        self.hist = [(ht, hv) for ht, hv in self.hist if t - ht <= TAP_WINDOW]
        if len(self.hist) < 3:
            return None
        (t1, v1), (t2, v2) = self.hist[-2], self.hist[-1]
        stopped = (v2 - v1) / max(t2 - t1, 1e-3) < V_STOP
        amp = v2 - min(hv for _, hv in self.hist)
        if stopped and amp > MIN_AMP and t - self.last_tap > FINGER_COOLDOWN:
            self.last_tap = t
            self.hist = [(t, self.level)]   # neu anfangen, damit nichts doppelt zählt
            return amp
        return None


class Typist:
    """Verwaltet Tipp-Erkennung für alle Finger und schreibt in den Text."""

    def __init__(self):
        self.taps = {}        # (hand, finger) -> FingerTap
        self.hand_last = {}   # hand -> Zeit des letzten Tipps
        self.text = ""
        self.flash = {}       # Key -> Zeit

    def update(self, board, detections, t):
        """detections: Liste (label, 21 Pixelpunkte). Gibt die gedrückten Tasten zurück."""
        pressed = []
        for label, pts in detections:
            p = np.asarray(pts, float)
            best = None
            for tip, base in FINGERS:
                tap = self.taps.setdefault((label, tip), FingerTap())
                amp = tap.update((p[tip][1] - p[base][1]) / board.u, t)
                if amp is not None and (best is None or amp > best[0]):
                    best = (amp, tip)
            if best is None or t - self.hand_last.get(label, -1e9) < HAND_COOLDOWN:
                continue
            key = board.key_at(p[best[1]])
            if key is not None:
                self.hand_last[label] = t
                self.press(key, t)
                pressed.append(key)
        seen = {label for label, _ in detections}
        self.taps = {k: v for k, v in self.taps.items() if k[0] in seen}
        return pressed

    def press(self, key, t):
        self.flash[key] = t
        if key.char == "\b":
            self.text = self.text[:-1]
        else:
            self.text += key.char


def draw_board(frame, board, typist, tips, t):
    overlay = frame.copy()
    hover = {board.key_at(p) for p in tips} - {None}
    for key in KEYS:
        poly = board.polygon(key)
        if t - typist.flash.get(key, -1e9) < 0.25:
            color = (0, 220, 0)
        elif key in hover:
            color = (200, 160, 0)
        else:
            color = (90, 60, 0)
        cv2.fillPoly(overlay, [poly], color)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
    scale = float(np.clip(board.u / 60, 0.3, 1.0))
    for key in KEYS:
        poly = board.polygon(key)
        cv2.polylines(frame, [poly], True, (255, 220, 120), 1, cv2.LINE_AA)
        cx, cy = poly.mean(axis=0)
        (tw, th), _ = cv2.getTextSize(key.label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.putText(frame, key.label, (int(cx - tw / 2), int(cy + th / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_textbar(frame, text, status, t):
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
    line = display(text.split("\n")[-1])
    cursor = "|" if int(t * 2) % 2 == 0 else " "
    shown = line[-60:]
    cv2.putText(frame, "> " + shown + cursor, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, status, (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 180, 180), 1, cv2.LINE_AA)


class Calibrator:
    """Wartet, bis zwei Hände CALIB_SECONDS lang stillhalten, und legt dann die Tastatur an."""

    def __init__(self):
        self.since = None
        self.ref = None

    def update(self, detections, t, frame_w):
        if len(detections) != 2:
            self.since = None
            return None, 0.0
        tips = np.array([np.asarray(pts, float)[8] for _, pts in detections])
        if self.ref is None or np.max(np.linalg.norm(tips - self.ref, axis=1)) > CALIB_MAX_MOVE * frame_w:
            self.ref, self.since = tips, t
        progress = (t - self.since) / CALIB_SECONDS
        if progress >= 1.0:
            self.since = self.ref = None
            return calibrate(detections[0][1], detections[1][1]), 1.0
        return None, progress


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
        raise SystemExit(f"Kamera {camera_index} konnte nicht geöffnet werden.")

    window = "Tisch-Tastatur (c = neu anlegen, x = Text loeschen, q = Ende)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    cv2.moveWindow(window, 50, 50)
    print("Tisch-Tastatur gestartet. Hände in Schreibposition auf den Tisch legen und stillhalten.")

    board, typist, calib = None, Typist(), Calibrator()
    start = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kein Bild von der Kamera.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.monotonic()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                               int((now - start) * 1000))

            detections = []
            for i, lms in enumerate(result.hand_landmarks):
                label = result.handedness[i][0].category_name if result.handedness else str(i)
                if any(label == d[0] for d in detections):
                    label += str(i)
                detections.append((label, [(lm.x * w, lm.y * h) for lm in lms]))

            if board is None:
                board, progress = calib.update(detections, now, w)
                status = (f"Haende in Schreibposition auflegen und stillhalten ... {int(progress * 100)}%"
                          if detections else "Beide Haende in Schreibposition auf den Tisch legen")
                if len(detections) == 2:
                    bar = int((w - 20) * min(progress, 1.0))
                    cv2.rectangle(frame, (10, h - 30), (10 + bar, h - 10), (0, 220, 0), -1)
                    cv2.rectangle(frame, (10, h - 30), (w - 10, h - 10), (255, 255, 255), 1)
            else:
                for key in typist.update(board, detections, now):
                    print(f"Taste: {key.label}")
                tips = [np.asarray(pts, float)[i] for _, pts in detections for i, _ in FINGERS]
                draw_board(frame, board, typist, tips, now)
                status = "Tippen: Finger anheben und auf den Tisch tippen  |  c = neu anlegen  |  x = loeschen"

            for lms in result.hand_landmarks:
                draw_hand(frame, lms)
            draw_textbar(frame, typist.text, status, now)

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                board, calib = None, Calibrator()
            if key == ord("x"):
                typist.text = ""
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    print("\nGetippter Text:\n" + typist.text)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
