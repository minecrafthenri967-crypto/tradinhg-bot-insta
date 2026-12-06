"""
Beamer-Tastatur: Der Beamer projiziert eine Tastatur auf den Tisch, die Kamera
(von oben) sieht deine Hände und erkennt, welche Taste du drückst.

Aufbau:
  - Beamer an den PC anschließen, in Windows "Erweitern" wählen (Win + P).
  - Kamera von oben auf den Tisch, Beamer strahlt auf denselben Bereich.
  - Kamera und Beamer danach nicht mehr bewegen.

Ablauf:
  1. Abgleich (automatisch, ca. 15 s): Der Beamer zeigt Streifenmuster.
     Dabei Hände weg vom Tisch und nichts bewegen.
  2. Tippen:
       Verweilen-Modus (Standard): Zeigefinger auf eine Taste halten, bis sie grün aufleuchtet (ca. 0,8 s).
       Pinch-Modus: Zeigefinger auf die Taste, Daumen an den Zeigefinger.

Tasten im Kamera-Fenster (vorher reinklicken):
  Pfeiltasten = Tastatur verschieben   + / - = größer / kleiner
  r = um 180° drehen   m = spiegeln   p = Modus wechseln
  k = neu abgleichen   x = Text löschen   q / ESC = Ende

Start:   Doppelklick auf start_beamer.bat  (oder: python beamer_tastatur.py [Kameranummer])
"""

import json
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from hand_tracking import BACKEND, MODEL_PATH, choose_camera, draw_hand, ensure_model
from keyboard import KEYS, display, draw_textbar

SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beamer_einstellungen.json")

# --- Einstellungen ----------------------------------------------------------
CODE_BITS = 4           # 2^4 = 16 Streifen pro Richtung beim Abgleich (grob = unschärfe-fest)
SETTLE = 0.9            # Wartezeit nach jedem Muster (Kamera-Verzögerung), Sekunden
AVG_FRAMES = 4          # so viele Kamerabilder pro Muster mitteln
MIN_CONTRAST = 12       # Mindest-Helligkeitsunterschied Muster/Gegenmuster

DWELL = 0.5             # Verweilen: so lange Finger ruhig auf der Taste halten (s)
DWELL_SPEED = 1.0       # Finger gilt als ruhig unter dieser Geschwindigkeit (Tastenbreiten/s)
SPEED_WINDOW = 0.2      # Geschwindigkeit über dieses Zeitfenster messen (mittelt Zittern weg)
PINCH_ON, PINCH_OFF = 0.30, 0.45

PPU = 60                # Pixel pro Tastenbreite auf der Zeichenfläche
UNITS_X0, UNITS_Y0 = -0.25, -1.75   # linke obere Ecke der Zeichenfläche in Tasten-Einheiten
UNITS_W, UNITS_H = 13.25, 4.5

ARROWS = {  # waitKeyEx-Codes (Windows, Linux)
    2424832: (-1, 0), 65361: (-1, 0), 2555904: (1, 0), 65363: (1, 0),
    2490368: (0, -1), 65362: (0, -1), 2621440: (0, 1), 65364: (0, 1),
}


# --- Bildschirme --------------------------------------------------------------
def list_monitors():
    """Liste (x, y, Breite, Höhe) aller Bildschirme. Nur unter Windows, sonst leer."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass
    monitors = []
    proc_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(wintypes.RECT), ctypes.c_ssize_t)

    def callback(hmon, hdc, rect, data):
        r = rect.contents
        monitors.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return 1

    user32.EnumDisplayMonitors(None, None, proc_type(callback), 0)
    return monitors


def pick_projector(monitors):
    others = [m for m in monitors if not (m[0] == 0 and m[1] == 0)]
    if len(others) == 1:
        return others[0]
    if len(others) > 1:
        for i, m in enumerate(others):
            print(f"  [{i}]  {m[2]}x{m[3]} an Position ({m[0]}, {m[1]})")
        while True:
            c = input("Welcher Bildschirm ist der Beamer? Nummer: ").strip()
            if c.isdigit() and int(c) < len(others):
                return others[int(c)]
    return None


# --- Abgleich Beamer <-> Kamera ----------------------------------------------
def gray_to_binary(g):
    n = g.copy()
    m = g >> 1
    while np.any(m):
        n ^= m
        m >>= 1
    return n


def pattern_image(axis, bit, inverse, pw, ph):
    cells = 2 ** CODE_BITS
    if axis == "x":
        idx = (np.arange(pw) * cells // pw)
        code = ((idx ^ (idx >> 1)) >> bit) & 1
        row = (code ^ int(inverse)).astype(np.uint8) * 255
        img = np.tile(row, (ph, 1))
    else:
        idx = (np.arange(ph) * cells // ph)
        code = ((idx ^ (idx >> 1)) >> bit) & 1
        col = (code ^ int(inverse)).astype(np.uint8) * 255
        img = np.tile(col[:, None], (1, pw))
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


class Mapping:
    """Abbildung Beamerpixel -> Kamerapixel: eine Perspektive (H) plus ein feines
    Korrekturgitter, das Objektiv-Verzerrung (z.B. Ultraweitwinkel) ausgleicht."""

    def __init__(self, H, residual):
        self.H = np.asarray(H, float)
        self.residual = np.asarray(residual, np.float32)   # (Zellen, Zellen, 2) in Kamerapixeln
        self._maps = None
        self._canvas_maps = (None, None)

    def cam_maps(self, pw, ph):
        """Für jeden Beamerpixel: wohin er im Kamerabild fällt (zwei float32-Bilder)."""
        if self._maps is None or self._maps[0].shape != (ph, pw):
            ys, xs = np.mgrid[0:ph, 0:pw].astype(np.float32)
            h = self.H.astype(np.float32)
            z = h[2, 0] * xs + h[2, 1] * ys + h[2, 2]
            cx = (h[0, 0] * xs + h[0, 1] * ys + h[0, 2]) / z
            cy = (h[1, 0] * xs + h[1, 1] * ys + h[1, 2]) / z
            res = cv2.resize(self.residual, (pw, ph), interpolation=cv2.INTER_LINEAR)
            self._maps = (cx + res[..., 0], cy + res[..., 1])
        return self._maps

    def render(self, canvas, canvas_to_cam, pw, ph):
        """Zeichenfläche (Tastatur) so ins Beamerbild umrechnen, dass sie auf dem Tisch
        genau an der gewünschten Stelle im Kamerabild landet."""
        key = (pw, ph, tuple(np.round(canvas_to_cam, 6).ravel()))
        if self._canvas_maps[0] != key:
            cx, cy = self.cam_maps(pw, ph)
            ai = np.linalg.inv(canvas_to_cam).astype(np.float32)
            z = ai[2, 0] * cx + ai[2, 1] * cy + ai[2, 2]
            mx = (ai[0, 0] * cx + ai[0, 1] * cy + ai[0, 2]) / z
            my = (ai[1, 0] * cx + ai[1, 1] * cy + ai[1, 2]) / z
            self._canvas_maps = (key, (mx, my))
        mx, my = self._canvas_maps[1]
        return cv2.remap(canvas, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    def to_dict(self):
        return {"P2C": self.H.tolist(), "residual": self.residual.tolist()}

    @staticmethod
    def from_dict(d):
        cells = 2 ** CODE_BITS
        res = d.get("residual") or np.zeros((cells, cells, 2)).tolist()
        return Mapping(d["P2C"], res)


def fill_grid(values, mask, sigma):
    """Lücken in einem Gitter weich auffüllen (normalisierte Faltung)."""
    num = cv2.GaussianBlur(values * mask[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(mask, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)[..., None], den


class Calibrator:
    """Zeigt nacheinander Streifenmuster (jeweils mit Gegenmuster, damit die automatische
    Belichtung der Kamera nicht stört) und berechnet daraus die Abbildung Beamer -> Kamera."""

    def __init__(self, pw, ph):
        self.pw, self.ph = pw, ph
        self.steps = [(axis, bit, inv) for axis in ("x", "y") for bit in range(CODE_BITS) for inv in (0, 1)]
        self.i = 0
        self.t0 = None
        self.acc = []
        self.caps = {}
        self.result = None
        self.error = None
        self.quality = ""

    @property
    def done(self):
        return self.result is not None or self.error is not None

    @property
    def progress(self):
        return self.i / len(self.steps)

    def step(self, frame, t):
        """Mit jedem Kamerabild aufrufen. Gibt das Bild zurück, das der Beamer zeigen soll."""
        if self.done:
            return np.zeros((self.ph, self.pw, 3), np.uint8)
        axis, bit, inv = self.steps[self.i]
        if self.t0 is None:
            self.t0 = t
        elif t - self.t0 >= SETTLE:
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
            self.acc.append(gray)
            if len(self.acc) >= AVG_FRAMES:
                self.caps[(axis, bit, inv)] = np.mean(self.acc, axis=0)
                self.acc, self.t0 = [], None
                self.i += 1
                if self.i == len(self.steps):
                    self._solve()
                    return np.zeros((self.ph, self.pw, 3), np.uint8)
                axis, bit, inv = self.steps[self.i]
        return pattern_image(axis, bit, inv, self.pw, self.ph)

    def _solve(self):
        h, w = next(iter(self.caps.values())).shape
        valid = np.ones((h, w), bool)
        codes = {}
        for axis in ("x", "y"):
            g = np.zeros((h, w), np.int64)
            for bit in range(CODE_BITS):
                diff = self.caps[(axis, bit, 0)] - self.caps[(axis, bit, 1)]
                valid &= np.abs(diff) > MIN_CONTRAST
                g |= (diff > 0).astype(np.int64) << bit
            codes[axis] = gray_to_binary(g)
        cells = 2 ** CODE_BITS
        ys, xs = np.nonzero(valid)
        ids = codes["y"][ys, xs] * cells + codes["x"][ys, xs]
        count = np.bincount(ids, minlength=cells * cells)
        sx = np.bincount(ids, weights=xs, minlength=cells * cells)
        sy = np.bincount(ids, weights=ys, minlength=cells * cells)
        present = count > 0
        if present.sum() < 6:
            self.error = ("Abgleich fehlgeschlagen: Muster kaum zu sehen. Beamer an, scharf gestellt, "
                          "Kamera auf das Beamerbild gerichtet? Raum etwas abdunkeln hilft.")
            return
        # Nur Zellen nehmen, die (fast) vollständig im Kamerabild liegen
        keep = present & (count >= 0.6 * np.median(count[present]))
        cell_ids = np.nonzero(keep)[0]
        cam_pts = np.stack([sx[cell_ids] / count[cell_ids], sy[cell_ids] / count[cell_ids]], 1)
        proj_pts = np.stack([((cell_ids % cells) + 0.5) * self.pw / cells,
                             ((cell_ids // cells) + 0.5) * self.ph / cells], 1)
        if len(cell_ids) < 6:
            self.error = "Abgleich fehlgeschlagen: zu wenige Musterfelder erkannt."
            return
        H, inliers = cv2.findHomography(proj_pts, cam_pts, cv2.RANSAC, 0.02 * w)
        if H is None or inliers.sum() < 6:
            self.error = "Abgleich fehlgeschlagen: Muster nicht eindeutig. Bitte nochmal (Taste k)."
            return
        # Restabweichung jedes Musterfelds von der reinen Perspektive = Objektiv-Verzerrung.
        fit = cv2.perspectiveTransform(proj_pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        diff = cam_pts - fit
        err = np.linalg.norm(diff, axis=1)
        ok = err < 0.08 * w                      # grobe Fehldecodierungen verwerfen
        grid = np.zeros((cells, cells, 2), np.float32)
        mask = np.zeros((cells, cells), np.float32)
        grid[cell_ids[ok] // cells, cell_ids[ok] % cells] = diff[ok]
        mask[cell_ids[ok] // cells, cell_ids[ok] % cells] = 1.0
        near, d_near = fill_grid(grid, mask, 0.7)
        far, d_far = fill_grid(grid, mask, 2.5)
        residual = np.where((d_near > 0.2)[..., None], near, np.where((d_far > 0.02)[..., None], far, 0.0))
        self.result = Mapping(H, residual.astype(np.float32))
        self.quality = f"Verzerrung bis {err[ok].max():.0f} px ausgeglichen"
        print(f"Abgleich ok: {int(ok.sum())} von {len(cell_ids)} Musterfeldern genutzt. "
              f"Abweichung ohne Entzerrung: im Mittel {err[ok].mean():.1f} px, maximal {err[ok].max():.1f} px.")


# --- Tastatur auf dem Tisch ---------------------------------------------------
class Layout:
    """Lage der Tastatur im Kamerabild (Mitte, Tastengröße in Kamera-Pixeln, Drehung, Spiegelung)."""

    def __init__(self, center, size, rot180=False, mirror=False):
        self.center, self.size, self.rot180, self.mirror = list(center), float(size), rot180, mirror

    def canvas_to_cam(self):
        cw, ch = UNITS_W * PPU, UNITS_H * PPU
        r = -1.0 if self.rot180 else 1.0
        mx = -1.0 if self.mirror else 1.0
        s = self.size / PPU
        T1 = np.array([[1, 0, -cw / 2], [0, 1, -ch / 2], [0, 0, 1]], float)
        S = np.diag([s * r * mx, s * r, 1.0])
        T2 = np.array([[1, 0, self.center[0]], [0, 1, self.center[1]], [0, 0, 1]], float)
        return T2 @ S @ T1

    def key_at(self, cam_pt):
        p = np.linalg.inv(self.canvas_to_cam()) @ np.array([cam_pt[0], cam_pt[1], 1.0])
        x = p[0] / p[2] / PPU + UNITS_X0
        y = p[1] / p[2] / PPU + UNITS_Y0
        row = int(round(y))
        for key in KEYS:
            if key.row == row and key.x <= x < key.x + key.width:
                return key
        return None

    def key_corners_cam(self, key):
        A = self.canvas_to_cam()
        pts = []
        for ux, uy in [(key.x, key.row - 0.5), (key.x + key.width, key.row - 0.5),
                       (key.x + key.width, key.row + 0.5), (key.x, key.row + 0.5)]:
            v = A @ np.array([(ux - UNITS_X0) * PPU, (uy - UNITS_Y0) * PPU, 1.0])
            pts.append(v[:2] / v[2])
        return np.array(pts, np.int32)


def draw_canvas(highlight):
    """Zeichnet die Tastatur aufrecht (aus deiner Sicht). highlight: Key -> Farbe.

    Auf Unschärfe ausgelegt: keine dünnen Rahmen, sondern dunkelgraue Tastenflächen mit
    schwarzen Lücken dazwischen und möglichst große, dicke Buchstaben."""
    img = np.zeros((int(UNITS_H * PPU), int(UNITS_W * PPU), 3), np.uint8)
    gap = int(PPU * 0.12)
    for key in KEYS:
        x1 = int((key.x - UNITS_X0) * PPU) + gap
        y1 = int((key.row - 0.5 - UNITS_Y0) * PPU) + gap
        x2 = int((key.x + key.width - UNITS_X0) * PPU) - gap
        y2 = int((key.row + 0.5 - UNITS_Y0) * PPU) - gap
        cv2.rectangle(img, (x1, y1), (x2, y2), highlight.get(key, (45, 45, 45)), -1)
        thick = max(2, int(PPU * 0.11))
        # Schrift so groß wie möglich: 75 % der Tastenhöhe bzw. 85 % der Breite
        scale = 1.0
        (tw, th), _ = cv2.getTextSize(key.label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        scale = min(0.75 * (y2 - y1) / th, 0.85 * (x2 - x1) / tw)
        (tw, th), _ = cv2.getTextSize(key.label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(img, key.label, ((x1 + x2 - tw) // 2, (y1 + y2 + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return img


# --- Hände --------------------------------------------------------------------
HAND_CONFIDENCE = 0.3   # niedriger = findet Hände bei Beamerlicht eher (Test mit deinem Video)
HAND_KEEP_FRAMES = 10   # so lange merkt sich das Programm eine kurz verschwundene Hand


def enhance(frame):
    """Kontrast verstärken (CLAHE). Hilft der Handerkennung im Lila-Beamerlicht deutlich."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class HandIds:
    """Gibt jeder Hand eine feste Nummer, über die Position des Handgelenks.
    (MediaPipe liefert die Hände in wechselnder Reihenfolge.)"""

    def __init__(self):
        self.known = {}   # Nummer -> (Handgelenk, zuletzt gesehen)
        self.next_id = 0
        self.frame = 0

    def assign(self, hands, frame_w):
        self.frame += 1
        free = dict(self.known)
        out = []
        for pts in hands:
            wrist = np.asarray(pts[0], float)
            best, best_d = None, 0.25 * frame_w
            for hid, (pos, _) in free.items():
                d = np.linalg.norm(wrist - pos)
                if d < best_d:
                    best, best_d = hid, d
            if best is None:
                best, self.next_id = self.next_id, self.next_id + 1
            else:
                del free[best]
            self.known[best] = (wrist, self.frame)
            out.append((str(best), pts))
        self.known = {h: v for h, v in self.known.items() if self.frame - v[1] <= HAND_KEEP_FRAMES}
        return out


# --- Tippen -------------------------------------------------------------------
class Typing:
    def __init__(self):
        self.text = ""
        self.mode = "verweilen"
        self.pointers = {}   # Hand -> Zustand
        self.flash = {}      # Key -> Zeit

    def press(self, key, t):
        self.flash[key] = t
        if key.char == "\b":
            self.text = self.text[:-1]
        else:
            self.text += key.char
        print(f"Taste: {key.label}")

    def update(self, layout, detections, t):
        """detections: Liste (label, 21 Kamerapunkte). Gibt Fortschritt pro Taste (0..1) zurück."""
        progress = {}
        for label, pts in detections:
            p = np.asarray(pts, float)
            st = self.pointers.setdefault(label, {"tip": p[8], "key": None, "since": t,
                                                  "hist": [], "armed": True, "pinched": False})
            st["seen"] = t
            st["tip"] = 0.5 * p[8] + 0.5 * st["tip"]           # leichte Glättung
            st["hist"] = [(ht, hp) for ht, hp in st["hist"] if t - ht <= SPEED_WINDOW] + [(t, st["tip"])]
            if self.mode == "verweilen":
                key = layout.key_at(st["tip"])
                t0, p0 = st["hist"][0]
                speed = (np.linalg.norm(st["tip"] - p0) / max(t - t0, SPEED_WINDOW / 2) / layout.size
                         if len(st["hist"]) > 1 else 0.0)
                if key is not st["key"]:
                    st.update(key=key, since=t, armed=True)
                elif speed > DWELL_SPEED:
                    st["since"] = t                              # Finger bewegt sich noch
                if key is not None and st["armed"]:
                    prog = (t - st["since"]) / DWELL
                    if prog >= 1.0:
                        self.press(key, t)
                        st["armed"] = False      # erst nach Verlassen der Taste wieder
                    else:
                        progress[key] = max(progress.get(key, 0.0), prog)
            else:
                palm = max(np.linalg.norm(p[0] - p[9]), 1.0)
                ratio = np.linalg.norm(p[4] - p[8]) / palm
                was = st["pinched"]
                st["pinched"] = ratio < (PINCH_OFF if was else PINCH_ON)
                if st["pinched"] and not was:
                    key = layout.key_at((p[4] + p[8]) / 2)
                    if key is not None:
                        self.press(key, t)
        # Kurz verschwundene Hände nicht sofort vergessen (MediaPipe verliert sie oft für 1-2 Bilder)
        self.pointers = {k: v for k, v in self.pointers.items() if t - v["seen"] <= 0.3}
        return progress

    def highlight(self, progress, t):
        hl = {}
        for key, prog in progress.items():
            hl[key] = (int(40 + 120 * prog), int(40 + 120 * prog), 0)
        for key, ft in self.flash.items():
            if t - ft < 0.3:
                hl[key] = (0, 200, 0)
        return hl


# --- Einstellungen speichern --------------------------------------------------
def save_settings(mapping, layout, proj_size):
    data = {**mapping.to_dict(), "center": layout.center, "size": layout.size,
            "rot180": layout.rot180, "mirror": layout.mirror, "proj_size": list(proj_size)}
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_settings(proj_size):
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            d = json.load(f)
        if list(d["proj_size"]) != list(proj_size):
            return None, None
        return Mapping.from_dict(d), Layout(d["center"], d["size"], d["rot180"], d["mirror"])
    except (OSError, ValueError, KeyError):
        return None, None


# --- Hauptprogramm ------------------------------------------------------------
def main(camera_index=None):
    ensure_model()
    if camera_index is None:
        camera_index = choose_camera()

    proj_win = "Beamer"
    cam_win = "Beamer-Tastatur (Kamera)"
    monitor = pick_projector(list_monitors())
    cv2.namedWindow(proj_win, cv2.WINDOW_NORMAL)
    if monitor is not None:
        mx, my, pw, ph = monitor
        cv2.moveWindow(proj_win, mx + 50, my + 50)
        cv2.setWindowProperty(proj_win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        print(f"Beamer gefunden: {pw}x{ph}")
    else:
        pw, ph = 1280, 720
        cv2.resizeWindow(proj_win, pw, ph)
        print("Kein zweiter Bildschirm gefunden! Beamer anschließen und mit Win + P auf 'Erweitern' stellen.")
        print("Notlösung: Fenster 'Beamer' von Hand auf den Beamer ziehen und dort maximieren.")

    cv2.namedWindow(cam_win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(cam_win, 960, 540)
    cv2.moveWindow(cam_win, 50, 50)

    cap = cv2.VideoCapture(camera_index, BACKEND)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {camera_index} konnte nicht geöffnet werden.")
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Kein Bild von der Kamera.")
    ch, cw = frame.shape[:2]

    mapping, layout = load_settings((pw, ph))
    calib = None if mapping is not None else Calibrator(pw, ph)
    if layout is None:
        layout = Layout((cw / 2, ch / 2), cw * 0.06)
    if mapping is not None:
        print("Gespeicherter Abgleich geladen. Falls die Tastatur daneben liegt: Taste k.")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=HAND_CONFIDENCE, min_hand_presence_confidence=HAND_CONFIDENCE,
        min_tracking_confidence=HAND_CONFIDENCE,
    )
    typing = Typing()
    hand_ids = HandIds()
    start = time.monotonic()
    message = ""
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kein Bild von der Kamera.")
                break
            now = time.monotonic()
            view = frame.copy()

            if calib is not None:
                proj_img = calib.step(frame, now)
                status = f"Abgleich laeuft ... {int(calib.progress * 100)}%  (Haende weg vom Tisch)"
                if calib.done:
                    if calib.result is not None:
                        mapping = calib.result
                        save_settings(mapping, layout, (pw, ph))
                        message = (f"Abgleich fertig ({calib.quality}). "
                                   "Q nicht links? -> m. Auf dem Kopf? -> r.")
                    else:
                        message = calib.error
                        print(message)
                    calib = None
            else:
                rgb = cv2.cvtColor(enhance(frame), cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                   int((now - start) * 1000))
                detections = hand_ids.assign([[(lm.x * cw, lm.y * ch) for lm in lms]
                                              for lms in result.hand_landmarks], cw)
                progress = typing.update(layout, detections, now) if mapping is not None else {}
                canvas = draw_canvas(typing.highlight(progress, now))
                if mapping is not None:
                    proj_img = mapping.render(canvas, layout.canvas_to_cam(), pw, ph)
                else:
                    proj_img = np.zeros((ph, pw, 3), np.uint8)
                for key in KEYS:
                    cv2.polylines(view, [layout.key_corners_cam(key)], True, (255, 220, 120), 1, cv2.LINE_AA)
                for lms in result.hand_landmarks:
                    draw_hand(view, lms)
                for label, pts in detections:      # Zeigefinger = "Cursor" jeder Hand
                    tip = tuple(int(v) for v in pts[8])
                    cv2.circle(view, tip, 14, (0, 255, 255), 3)
                    cv2.putText(view, f"Hand {label}", (tip[0] + 16, tip[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                status = (f"Modus: {typing.mode} (p)  |  Pfeile/+/- verschieben  |  r drehen  m spiegeln  "
                          f"|  k neu abgleichen  |  x loeschen")
                if message:
                    status = message

            draw_textbar(view, typing.text, status, now)
            cv2.imshow(proj_win, proj_img)
            cv2.imshow(cam_win, view)

            key = cv2.waitKeyEx(1)
            if key == -1:
                continue
            message = ""
            if key in (ord("q"), 27):
                break
            changed = True
            if key in ARROWS:
                dx, dy = ARROWS[key]
                layout.center[0] += dx * layout.size * 0.25
                layout.center[1] += dy * layout.size * 0.25
            elif key in (ord("+"), ord("=")):
                layout.size *= 1.08
            elif key == ord("-"):
                layout.size /= 1.08
            elif key == ord("r"):
                layout.rot180 = not layout.rot180
            elif key == ord("m"):
                layout.mirror = not layout.mirror
            elif key == ord("p"):
                typing.mode = "pinch" if typing.mode == "verweilen" else "verweilen"
                changed = False
            elif key == ord("k"):
                calib, mapping, changed = Calibrator(pw, ph), None, False
            elif key == ord("x"):
                typing.text, changed = "", False
            else:
                changed = False
            if changed and mapping is not None:
                save_settings(mapping, layout, (pw, ph))

    print("\nGetippter Text:\n" + typing.text)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
