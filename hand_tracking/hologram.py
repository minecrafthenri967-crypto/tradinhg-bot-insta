"""
"Iron Man"-Hologramme: 3D-Objekte mit den Händen greifen und bewegen.

Gesten:
  - Daumen + Zeigefinger zusammen (Pinch) auf einem Objekt -> greifen
  - Hand bewegen                -> Objekt folgt
  - Hand zur Kamera / weg       -> Objekt kommt näher / geht weiter weg
  - Hand drehen                 -> Objekt dreht sich mit
  - Zweite Hand pincht dasselbe Objekt, Hände auseinander/zusammen -> größer/kleiner
  - Loslassen: Finger öffnen

Start:   Doppelklick auf start_hologram.bat  (oder: python hologram.py [Kameranummer])
Beenden: Taste "q", ESC oder Fenster schließen
"""

import math
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from hand_tracking import BACKEND, MODEL_PATH, choose_camera, draw_hand, ensure_model

# --- Einstellungen ----------------------------------------------------------
PINCH_ON = 0.30     # Abstand Daumen-Zeigefinger / Handflächenlänge: darunter = gegriffen
PINCH_OFF = 0.45    # darüber = losgelassen (Abstand zu PINCH_ON verhindert Flackern)
# Glättung (One-Euro-Filter): MIN_CUTOFF kleiner = ruhiger im Stillstand,
# BETA größer = weniger Verzögerung bei schnellen Bewegungen
POS_MIN_CUTOFF, POS_BETA = 0.5, 0.02      # Position (Pixel)
DEPTH_MIN_CUTOFF, DEPTH_BETA = 0.5, 2.0   # Tiefe (Meter)
ANGLE_MIN_CUTOFF, ANGLE_BETA = 0.8, 0.3   # Drehung (Radiant)
DEPTH_GAIN = 1.5    # >1 = Objekt reagiert stärker auf Hand vor/zurück
Z_MIN, Z_MAX = 300.0, 2500.0       # Tiefe (nah / fern)
SIZE_MIN, SIZE_MAX = 20.0, 300.0   # Objektgröße
IDLE_SPIN = 0.6     # Drehung pro Sekunde, wenn ein Objekt nicht gehalten wird

# --- 3D-Formen (Eckpunkte um den Ursprung, Flächen als Index-Listen) --------
SHAPES = {
    "wuerfel": (
        np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float),
        [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)],
    ),
    "pyramide": (
        np.array([[-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1], [0, -1.2, 0]], float),
        [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    ),
    "oktaeder": (
        np.array([[1.3, 0, 0], [-1.3, 0, 0], [0, 1.3, 0], [0, -1.3, 0], [0, 0, 1.3], [0, 0, -1.3]], float),
        [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)],
    ),
}


def rotation(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz_m @ ry_m @ rx_m


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Obj:
    """Ein Hologramm. Position = Bildschirmpunkt (sx, sy) + Tiefe z."""

    def __init__(self, shape, sx, sy, size, color, z=800.0):
        self.verts, self.faces = SHAPES[shape]
        self.sx, self.sy, self.z = sx, sy, z
        self.size = size
        self.rot = [0.4, 0.6, 0.0]
        self.color = color
        self.held_by = None      # Hand, die das Objekt bewegt
        self.scaled_by = None    # zweite Hand, die skaliert
        self.hover = False

    def project(self, w, h):
        f, cx, cy = float(w), w / 2, h / 2
        center = np.array([(self.sx - cx) * self.z / f, (self.sy - cy) * self.z / f, self.z])
        world = center + (self.verts * self.size) @ rotation(*self.rot).T
        z = np.maximum(world[:, 2], 1.0)
        pts = np.stack([cx + f * world[:, 0] / z, cy + f * world[:, 1] / z], axis=1)
        return pts, world[:, 2]

    def screen_radius(self, w):
        return self.size * 1.5 * w / self.z


class OneEuro:
    """One-Euro-Filter: glättet stark bei langsamer Bewegung, kaum bei schneller."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        return self.x


class HandState:
    def __init__(self):
        self.pinched = False
        self.just_pinched = False
        self.point = None        # geglätteter Pinch-Punkt (Mitte Daumen/Zeigefinger)
        self.depth = 0.5         # geglätteter Abstand Hand-Kamera (Meter, geschätzt)
        self.angle = 0.0         # geglättete Handdrehung im Bild (ohne Sprung bei ±180°)
        self.grab = None         # Werte zum Zeitpunkt des Greifens
        self._raw_angle = None
        self._unwrapped = 0.0
        self.f_point = OneEuro(POS_MIN_CUTOFF, POS_BETA)
        self.f_depth = OneEuro(DEPTH_MIN_CUTOFF, DEPTH_BETA)
        self.f_angle = OneEuro(ANGLE_MIN_CUTOFF, ANGLE_BETA)


def estimate_depth(pts, world, frame_w, frame_h):
    """Abstand Hand-Kamera in Metern über solvePnP (3D-Handmodell <-> 2D-Punkte).
    Robuster gegen Kippen der Hand als die bloße Handgröße im Bild."""
    p = np.asarray(pts, float)
    if world is not None:
        K = np.array([[frame_w, 0, frame_w / 2], [0, frame_w, frame_h / 2], [0, 0, 1]], float)
        ok, _, tvec = cv2.solvePnP(np.asarray(world, float), p, K, None, flags=cv2.SOLVEPNP_SQPNP)
        z = float(np.ravel(tvec)[2])
        if ok and 0.05 < z < 5.0:
            return z
    # Fallback: Handflächenlänge (~9 cm) über Lochkamera-Modell
    palm = max(np.linalg.norm(p[9] - p[0]), 1.0)
    return 0.09 * frame_w / palm


def hand_features(pts):
    """pts: 21 (x, y) Pixelpunkte -> (Pinch-Verhältnis, Pinch-Punkt, Winkel)."""
    p = np.asarray(pts, float)
    palm = max(np.linalg.norm(p[9] - p[0]), 1.0)
    ratio = np.linalg.norm(p[4] - p[8]) / palm
    point = (p[4] + p[8]) / 2
    angle = math.atan2(p[9][1] - p[0][1], p[9][0] - p[0][0])
    return ratio, point, angle


def update_hands(states, detections, t, frame_w=1280, frame_h=720):
    """detections: Liste (label, 21 Punkte, 3D-Weltpunkte oder None), t = Zeit in s.
    Aktualisiert states, gibt verschwundene Hände zurück."""
    seen = set()
    for label, pts, world in detections:
        ratio, point, angle = hand_features(pts)
        st = states.setdefault(label, HandState())
        st.point = st.f_point(point, t)
        st.depth = float(st.f_depth(estimate_depth(pts, world, frame_w, frame_h), t))
        # Winkel "abwickeln", damit beim Übergang von +180° auf -180° nichts springt
        if st._raw_angle is not None:
            st._unwrapped += wrap_angle(angle - st._raw_angle)
        st._raw_angle = angle
        st.angle = float(st.f_angle(st._unwrapped, t))
        was = st.pinched
        st.pinched = ratio < PINCH_ON if not was else ratio < PINCH_OFF
        st.just_pinched = st.pinched and not was
        seen.add(label)
    gone = [label for label in states if label not in seen]
    for label in gone:
        del states[label]
    return gone


def release(objects, label):
    for o in objects:
        if o.held_by == label:           # Haltende Hand lässt los -> Objekt komplett frei
            o.held_by = None
            o.scaled_by = None
        if o.scaled_by == label:
            o.scaled_by = None


def object_at(objects, point, w):
    best, best_d = None, float("inf")
    for o in objects:
        d = math.hypot(point[0] - o.sx, point[1] - o.sy)
        if d < o.screen_radius(w) and d < best_d:
            best, best_d = o, d
    return best


def interact(states, objects, w, dt):
    for o in objects:
        o.hover = False

    for label, st in states.items():
        target = object_at(objects, st.point, w)
        if target is not None and not st.pinched:
            target.hover = True

        if not st.pinched:
            release(objects, label)
            st.grab = None
            continue

        if st.just_pinched and target is not None:
            if target.held_by is None:
                target.held_by = label
                st.grab = dict(dx=target.sx - st.point[0], dy=target.sy - st.point[1],
                               z=target.z, depth=st.depth, angle=st.angle, rz=target.rot[2])
            elif target.held_by != label and target.scaled_by is None:
                other = states.get(target.held_by)
                if other is not None:
                    target.scaled_by = label
                    st.grab = dict(dist=max(np.linalg.norm(st.point - other.point), 80.0),
                                   size=target.size)

    for o in objects:
        h = states.get(o.held_by) if o.held_by else None
        if h is not None and h.grab is not None and "dx" in h.grab:
            g = h.grab
            o.sx, o.sy = h.point[0] + g["dx"], h.point[1] + g["dy"]
            o.z = float(np.clip(g["z"] * (h.depth / g["depth"]) ** DEPTH_GAIN, Z_MIN, Z_MAX))
            o.rot[2] = g["rz"] + (h.angle - g["angle"])
        else:
            o.rot[1] += IDLE_SPIN * dt

        s = states.get(o.scaled_by) if o.scaled_by else None
        if s is not None and h is not None and s.grab is not None and "size" in s.grab:
            d = np.linalg.norm(s.point - h.point)
            o.size = float(np.clip(s.grab["size"] * d / s.grab["dist"], SIZE_MIN, SIZE_MAX))

    # Gegriffene Objekte nach vorne
    objects.sort(key=lambda o: o.held_by is not None)


def render(frame, objects, states):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    edges = []
    for o in sorted(objects, key=lambda o: -o.z):          # hinten zuerst
        pts, depth = o.project(w, h)
        faces = sorted(o.faces, key=lambda f: -np.mean(depth[list(f)]))
        for face in faces:
            poly = pts[list(face)].astype(np.int32)
            cv2.fillPoly(overlay, [poly], o.color)
            edges.append((poly, o))
    frame[:] = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    for poly, o in edges:
        active = o.held_by is not None
        color = (255, 255, 255) if active else (tuple(min(255, c + 80) for c in o.color))
        cv2.polylines(frame, [poly], True, color, 3 if (active or o.hover) else 1, cv2.LINE_AA)

    for st in states.values():
        if st.point is not None:
            p = tuple(int(v) for v in st.point)
            cv2.circle(frame, p, 12 if st.pinched else 8,
                       (0, 255, 255) if st.pinched else (255, 255, 0), -1 if st.pinched else 2)


def make_objects(w, h):
    # Ein einzelner Würfel in der Bildmitte.
    # Weitere Objekte einfach als Zeile ergänzen, z.B.:
    #   Obj("pyramide", w * 0.25, h * 0.5, 70, (0, 165, 255)),
    #   Obj("oktaeder", w * 0.75, h * 0.5, 60, (255, 0, 200)),
    return [
        Obj("wuerfel", w * 0.5, h * 0.5, 100, (255, 200, 0)),     # cyan-blau (BGR)
    ]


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

    window = "Hologramme (q = Ende)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    cv2.moveWindow(window, 50, 50)

    print("Hologramm-Modus gestartet. Im Fenster sollte ein Würfel in der Mitte schweben.")
    states, objects = {}, None
    start = last = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kein Bild von der Kamera.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if objects is None:
                objects = make_objects(w, h)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now = time.monotonic()
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                               int((now - start) * 1000))

            detections = []
            for i, lms in enumerate(result.hand_landmarks):
                label = result.handedness[i][0].category_name if result.handedness else str(i)
                if any(label == d[0] for d in detections):
                    label += str(i)
                world = None
                if result.hand_world_landmarks and i < len(result.hand_world_landmarks):
                    world = [(lm.x, lm.y, lm.z) for lm in result.hand_world_landmarks[i]]
                detections.append((label, [(lm.x * w, lm.y * h) for lm in lms], world))

            for label in update_hands(states, detections, now, w, h):
                release(objects, label)
            interact(states, objects, w, now - last)
            last = now

            for lms in result.hand_landmarks:
                draw_hand(frame, lms)
            render(frame, objects, states)
            cv2.putText(frame, "HOLOGRAMM-MODUS  |  Pinch = greifen  |  r = Reset  |  q = Ende",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):              # Objekte zurücksetzen
                objects = make_objects(w, h)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
