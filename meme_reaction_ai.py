#!/usr/bin/env python3
"""
meme_reaction_ai.py - meme reactions on top of your face, live in Zoom / Meet.

Rewritten for the 11 memes in assets/. Expression thresholds are measured in
standard deviations above your own resting face (7 seconds of calibration).
Hand gestures use your own calibrated hand geometry (4 short prompts).

  python meme_reaction_ai.py --calibrate          # face + hands
  python meme_reaction_ai.py --calibrate-hands    # hands only (keep face calib)
  python meme_reaction_ai.py [--camera 1] [--no-vcam] [--size 640x480] [--no-flip]

Keys:  q quit   d toggle HUD   c recalibrate face   1-9 0 - force-show a pose
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# pose -> exact file name inside assets/. Rename a file? Change it here.
ASSET_FILES = {
    "time_out":        "time_out.jpeg",
    "heart":           "heart.jpeg",
    "crashing_out":    "crashing_out.jpeg",
    "absolute_cinema": "absolute_cinema.png",
    "middle_finger":   "David Schwimmer Middle Finger GIF.gif",
    "excited":         "Excited Season 1 GIF by The Office.gif",
    "friday":          "Its Friday GIF by HBO Max.gif",
    "lemme_think":     "Lemme Think GIF.gif",
    "stop_it":         "Stop It Get Some Help GIF.gif",
    "the_office":      "The Office GIF.gif",
    "think_about_it":  "Think About It GIF by Identity.gif",
}
POSES = list(ASSET_FILES)
TEST_KEYS = "1234567890-"[:len(POSES)]

# Gestures:
#   time_out        referee "T" with both hands
#   heart           heart hands (index tips + thumb tips touch)
#   absolute_cinema both hands raised like the meme (palms open, spread apart, above eyes)
#   crashing_out    both hands on head + mouth wide open
#   middle_finger   both hands joined together, palms closed/clasped 
#   excited         index finger pointing toward the screen/camera
#   friday          Chris Tucker "DAMN!" — jaw drop >= 0.56 (no hands needed)
#   lemme_think     index finger on chin + mouth open
#   stop_it         open palm held up beside your head
#   the_office      jaw >= 0.30 + a palm-up hand raised near the face
#   think_about_it  one hand up + head turn >= 0.25

FACE_SCALE = 2.0
HOLD_FRAMES = 10
ARM = {
    "the_office": 6, "friday": 8, "lemme_think": 6, "crashing_out": 4,
    "excited": 5, "stop_it": 5, "think_about_it": 4, "middle_finger": 4,
    "absolute_cinema": 6,
}

Z = dict(jaw_open=6.0, scream_jaw=3.5, squint=4.0)
Z_CAP = 8.0
FLOOR = dict(jaw_open=0.30, scream_jaw=0.18, squint=0.18)
T = dict(head_turn=0.15)

CALIB_FILE = "calibration.json"
CALIB_SECONDS = 7.0
CALIB_WARMUP = 1.5
CALIB_MIN_SAMPLES = 30
SIGMA_FLOOR = 0.015
SIGMA_CEIL = 0.080
CALIB_VERSION = 2

GENERIC_SIGMA = 0.035
GENERIC_MEAN = {
    "jawOpen": 0.08, "eyeSquintLeft": 0.10, "eyeSquintRight": 0.10,
    "eyeBlinkLeft": 0.10, "eyeBlinkRight": 0.10,
}

# Hand defaults used when hands weren't calibrated.
HAND_DEFAULTS = {
    "hand_scale":      None,
    "ext_ratio":       [1.20, 1.20, 1.20, 1.20],
    "curl_ratio":      [0.75, 0.75, 0.75, 0.75],
    "point_dy":        0.50,   # normalized by hand_scale
    "point_dx":        0.60,   # normalized by hand_scale
    "palm_open_min":   4,
    "thumb_index_gap": 0.30,   # fraction of face width
}

MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}
HERE = os.path.dirname(os.path.abspath(__file__))


def ensure_models():
    mdir = os.path.join(HERE, "models")
    os.makedirs(mdir, exist_ok=True)
    paths = {}
    for name, url in MODELS.items():
        path = os.path.join(mdir, name)
        if not os.path.exists(path):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths


def preflight(model_path):
    """Open a detector in a throwaway subprocess: bad macOS builds abort() uncatchably."""
    code = (
        "import sys\n"
        "from mediapipe.tasks import python as t\n"
        "from mediapipe.tasks.python import vision\n"
        "vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(\n"
        "    base_options=t.BaseOptions(model_asset_path=sys.argv[1]),\n"
        "    running_mode=vision.RunningMode.VIDEO, num_faces=1,\n"
        "    output_face_blendshapes=True)).close()\n"
    )
    proc = subprocess.run([sys.executable, "-c", code, model_path], capture_output=True, text=True)
    if proc.returncode == 0:
        return
    err = (proc.stderr or "") + (proc.stdout or "")
    print(f"\nMediaPipe cannot start a detector here (python {platform.python_version()}, "
          f"mediapipe {getattr(mp, '__version__', '?')}, exit {proc.returncode}).\n")
    if "Service is unavailable" in err or "MetalHelper" in err or proc.returncode == -6:
        print("Cause: mediapipe 0.10.30+ ships macOS wheels that abort on startup.\n"
              "Fix (Python 3.11 or 3.12) - install the pinned set:\n"
              "  pip install -r requirements.txt\n"
              "If you already installed something newer by hand, force it back:\n"
              '  pip install "mediapipe==0.10.21" "numpy<2" "opencv-python<5" "opencv-contrib-python<5"\n')
    else:
        print(err[-1500:])
    sys.exit(1)


def build_detectors(model_paths):
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["face_landmarker.task"]),
        running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["hand_landmarker.task"]),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["pose_landmarker_lite.task"]),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    return face, hand, pose


class Clock:
    """Strictly increasing timestamps for the life of a detector, recalibrations included."""

    def __init__(self):
        self.t0, self.last = time.monotonic(), -1

    def next(self):
        self.last = max(int((time.monotonic() - self.t0) * 1000), self.last + 1)
        return self.last


class Baseline:
    """Your resting face (mean+sigma per channel) plus learned hand stats."""

    def __init__(self, mean=None, sigma=None, samples=0, made=None, hands=None):
        self.mean = mean or {}
        self.sigma = sigma or {}
        self.samples = samples
        self.made = made
        self.hands = hands or {}
        self.generic = not self.mean

    def z(self, name, value):
        """How far above your neutral this channel is, in standard deviations."""
        if self.generic:
            return (value - GENERIC_MEAN.get(name, 0.02)) / GENERIC_SIGMA
        m = self.mean.get(name)
        if m is None:
            return (value - GENERIC_MEAN.get(name, 0.02)) / GENERIC_SIGMA
        return (value - m) / self.sigma.get(name, SIGMA_CEIL)

    @property
    def neutral_turn(self):
        return self.mean.get("turn_signed", 0.0) if not self.generic else 0.0

    def save(self, path):
        with open(path, "w") as fh:
            json.dump({"version": CALIB_VERSION, "made": self.made, "samples": self.samples,
                       "mean": self.mean, "sigma": self.sigma, "hands": self.hands},
                      fh, indent=1, sort_keys=True)

    @staticmethod
    def load(path):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return Baseline()
        if data.get("version") != CALIB_VERSION or not data.get("mean"):
            return Baseline()
        return Baseline(data["mean"], data.get("sigma", {}), data.get("samples", 0),
                        data.get("made"), data.get("hands", {}))


class Collector:
    """Running mean and standard deviation per channel, over the calibration window."""

    def __init__(self):
        self.n, self.s, self.ss = 0, {}, {}

    def add(self, face):
        self.n += 1
        for name, v in list(face.bs.items()) + [("turn_signed", face.turn_signed)]:
            self.s[name] = self.s.get(name, 0.0) + v
            self.ss[name] = self.ss.get(name, 0.0) + v * v

    def finish(self):
        mean, sigma = {}, {}
        for name, total in self.s.items():
            m = total / self.n
            var = max(self.ss[name] / self.n - m * m, 0.0)
            mean[name] = round(m, 5)
            sigma[name] = round(min(max(var ** 0.5, SIGMA_FLOOR), SIGMA_CEIL), 5)
        sigma["turn_signed"] = min(max(sigma.get("turn_signed", 0.02), 0.01), 0.10)
        return Baseline(mean, sigma, self.n, time.strftime("%Y-%m-%d %H:%M"))


class HandCollector:
    """Median stats for one hand-calibration prompt."""

    def __init__(self, kind):
        self.kind = kind
        self.samples = []

    def add(self, h):
        s = {}
        d0 = dist(h.pts[0], h.pts[9])
        if d0 < 1e-3:
            return
        s["hand_scale"] = d0
        s["ext_ratio"] = [dist(h.pts[0], h.pts[t]) / max(dist(h.pts[0], h.pts[t - 2]), 1e-3)
                          for t in (8, 12, 16, 20)]
        s["thumb_index_gap"] = dist(h.pts[4], h.pts[8]) / d0
        s["point_dy"] = (h.palm[1] - h.index[1]) / d0
        s["point_dx"] = abs(h.index[0] - h.palm[0]) / d0
        s["ext_count"] = sum(h.ext)
        self.samples.append(s)

    def finish(self):
        if not self.samples:
            return {}
        med = lambda key: float(np.median([s[key] for s in self.samples]))
        med_arr = lambda key: [float(np.median([s[key][i] for s in self.samples])) for i in range(4)]
        k = self.kind
        if k == "open":
            return {"hand_scale": med("hand_scale"),
                    "ext_ratio": med_arr("ext_ratio"),
                    "palm_open_min": int(np.median([s["ext_count"] for s in self.samples]))}
        if k == "fist":
            return {"curl_ratio": med_arr("ext_ratio")}
        if k == "point":
            return {"point_dy": med("point_dy"), "point_dx": med("point_dx")}
        if k == "heart":
            return {"thumb_index_gap": med("thumb_index_gap")}
        return {}


def calibration_warnings(base):
    """Catch the ways a calibration goes wrong: mid-expression, or fidgeting."""
    out = []
    if base.mean.get("jawOpen", 0) > 0.30:
        out.append("your mouth looks like it was open - don't talk during calibration")
    if max(base.mean.get("eyeSquintLeft", 0), base.mean.get("eyeSquintRight", 0)) > 0.30:
        out.append("you were squinting - relax your eyes")
    pinned = sum(1 for k, v in base.sigma.items() if v >= SIGMA_CEIL)
    if pinned > 12:
        out.append("you moved a lot - sit still and try again for a tighter baseline")
    return out


def run_calibration(cap, face_det, clock, args, W, H, window):
    """Watch a bored face for CALIB_SECONDS and learn what its channels rest at."""
    print(f"\nCalibrating for {CALIB_SECONDS:.0f}s. Sit how you normally sit, look at the "
          "camera, hold a bored face.\nBlinking is fine. Don't talk, smile or raise your eyebrows.")
    col, start, seen_face = Collector(), time.monotonic(), 0
    while True:
        elapsed = time.monotonic() - start
        if elapsed > CALIB_SECONDS:
            break
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[0] != H or frame.shape[1] != W:
            frame = cv2.resize(frame, (W, H))
        if not args.no_flip:
            frame = cv2.flip(frame, 1)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        fr = face_det.detect_for_video(mp_img, clock.next())
        face = Face(fr.face_landmarks[0], fr.face_blendshapes[0] if fr.face_blendshapes else None, W, H) \
            if fr.face_landmarks else None
        if face is not None:
            seen_face += 1
            if elapsed > CALIB_WARMUP and face.bs:
                col.add(face)
        draw_calibration(frame, elapsed, col.n, face)
        cv2.imshow(window, frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            print("Calibration cancelled.")
            return None

    if col.n < CALIB_MIN_SAMPLES:
        print(f"Calibration failed: only {col.n} usable frames"
              f"{' - your face was never detected' if not seen_face else ''}.\n"
              "  - light your face from the front, sit head-and-shoulders in frame, and try again")
        return None
    base = col.finish()
    print(f"Calibrated on {base.samples} frames. Your neutral face:")
    for name in ("jawOpen", "eyeSquintLeft"):
        if name in base.mean:
            print(f"  {name:16s} {base.mean[name]:.3f} +/- {base.sigma[name]:.3f}")
    for w in calibration_warnings(base):
        print(f"  ! {w}")
    return base


HAND_PROMPTS = [
    ("open",  "HOLD A FLAT OPEN PALM to the camera, fingers spread", 3.0),
    ("fist",  "MAKE A FIST, fingers fully curled",                    3.0),
    ("point", "POINT YOUR INDEX FINGER AT THE CAMERA",                3.0),
    ("heart", "MAKE A HEART SHAPE WITH BOTH HANDS",                   3.0),
]


def run_hand_calibration(cap, face_det, hand_det, clock, args, W, H, window):
    print("\nHand calibration: 4 short prompts, 3s each. Follow the on-screen text.")
    learned = {}
    for kind, prompt, secs in HAND_PROMPTS:
        col, start = HandCollector(kind), time.monotonic()
        while True:
            elapsed = time.monotonic() - start
            if elapsed > secs:
                break
            ok, frame = cap.read()
            if not ok:
                return learned
            if frame.shape[0] != H or frame.shape[1] != W:
                frame = cv2.resize(frame, (W, H))
            if not args.no_flip:
                frame = cv2.flip(frame, 1)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ts = clock.next()
            face_det.detect_for_video(mp_img, ts)          # keep face stream warm
            hr = hand_det.detect_for_video(mp_img, ts)
            if hr.hand_landmarks:
                for lm in hr.hand_landmarks:
                    col.add(Hand(lm, W, H))
            left = max(0.0, secs - elapsed)
            cv2.rectangle(frame, (0, 0), (W, 110), (0, 0, 0), -1)
            cv2.putText(frame, f"HAND CALIBRATION - {prompt}", (16, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"{left:0.1f}s   {len(col.samples)} samples"
                        + ("" if col.samples else "   NO HAND"),
                        (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255) if col.samples else (0, 140, 255), 2)
            done = int(W * min(elapsed / secs, 1.0))
            cv2.rectangle(frame, (0, 98), (done, 110), (0, 220, 0), -1)
            if hr.hand_landmarks:
                for lm in hr.hand_landmarks:
                    for p in lm:
                        cv2.circle(frame, (int(p.x * W), int(p.y * H)), 3, (0, 220, 0), -1)
            cv2.imshow(window, frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                print("Hand calibration cancelled.")
                return learned
        if len(col.samples) < 10:
            print(f"  {kind}: too few samples ({len(col.samples)}) - keeping default")
        else:
            got = col.finish()
            if kind == "point":  # guard against a bad "point" capture
                got["point_dy"] = max(got.get("point_dy", 0.5), 0.35)
                got["point_dx"] = max(got.get("point_dx", 0.6), 0.30)
            learned.update(got)
            print(f"  {kind}: {got}")
    return learned


def draw_calibration(img, elapsed, samples, face):
    H, W = img.shape[:2]
    left = max(0.0, CALIB_SECONDS - elapsed)
    cv2.rectangle(img, (0, 0), (W, 96), (0, 0, 0), -1)
    cv2.putText(img, "CALIBRATING - hold a bored face", (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    cv2.putText(img, f"{left:0.1f}s   {samples} frames" + ("" if face is not None else "   NO FACE"),
                (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255) if face is not None else (0, 140, 255), 2)
    done = int(W * min(elapsed / CALIB_SECONDS, 1.0))
    cv2.rectangle(img, (0, 84), (done, 96), (0, 220, 0), -1)
    if face is not None:
        x0, y0, x1, y1 = face.box
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 0), 1)


class Asset:
    """One reaction: a list of BGRA frames plus per-frame durations (ms) for GIFs."""

    def __init__(self, frames, durations):
        self.frames = frames
        self.durations = durations
        self.cum = np.cumsum(durations)
        self.total = int(self.cum[-1])
        h, w = frames[0].shape[:2]
        self.aspect = w / h
        self._cache = {}

    def frame_at(self, ms):
        if len(self.frames) == 1:
            return 0
        return int(np.searchsorted(self.cum, ms % self.total, side="right"))

    def scaled(self, idx, height):
        key = (idx, height)
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            w = max(1, int(round(height * self.aspect)))
            self._cache[key] = cv2.resize(self.frames[idx], (w, height), interpolation=cv2.INTER_AREA)
        return self._cache[key]


def to_bgra(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def placeholder(label):
    img = np.zeros((300, 300, 4), np.uint8)
    cv2.circle(img, (150, 150), 140, (0, 0, 255, 220), -1)
    cv2.putText(img, label, (12, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255, 255), 2)
    return Asset([img], [100])


def find_asset_file(pose):
    adir = os.path.join(HERE, "assets")
    if not os.path.isdir(adir):
        return None
    exact = os.path.join(adir, ASSET_FILES.get(pose, ""))
    if ASSET_FILES.get(pose) and os.path.isfile(exact):
        return exact
    exts = (".gif", ".png", ".jpg", ".jpeg")
    for fn in sorted(os.listdir(adir)):  # fallback: pose.ext or anything_pose.ext
        stem, ext = os.path.splitext(fn)
        if ext.lower() in exts and (stem == pose or stem.endswith("_" + pose)):
            return os.path.join(adir, fn)
    return None


def load_asset(pose):
    path = find_asset_file(pose)
    if path is None:
        print(f"  {pose:16s} missing -> placeholder")
        return placeholder(pose)
    frames, durations = [], []
    if path.lower().endswith(".gif"):
        from PIL import Image, ImageSequence
        with Image.open(path) as im:
            for f in ImageSequence.Iterator(im):
                frames.append(cv2.cvtColor(np.array(f.convert("RGBA")), cv2.COLOR_RGBA2BGRA))
                durations.append(max(20, int(f.info.get("duration", 100))))
    else:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            frames, durations = [to_bgra(img)], [100]
    if not frames:
        print(f"  {pose:16s} could not read {os.path.basename(path)} -> placeholder")
        return placeholder(pose)
    print(f"  {pose:16s} {os.path.basename(path)}  ({len(frames)} frame{'s' if len(frames) > 1 else ''})")
    return Asset(frames, durations)


def overlay(frame, sprite, x, y):
    """Alpha-composite BGRA sprite onto BGR frame at top-left (x, y), clipped to the frame."""
    H, W = frame.shape[:2]
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return frame
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (a * s[:, :, :3] + (1 - a) * roi).astype(np.uint8)
    return frame


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class Face:
    def __init__(self, lms, blendshapes, W, H):
        p = np.array([[l.x * W, l.y * H] for l in lms], np.float32)
        self.pts = p
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        self.box = (int(x0), int(y0), int(x1), int(y1))
        self.w, self.h = float(x1 - x0), float(y1 - y0)
        self.center = ((x0 + x1) / 2, (y0 + y1) / 2)
        self.nose, self.chin, self.top = p[1], p[152], p[10]
        self.mouth = (p[13] + p[14]) / 2
        self.eye_y = float((p[33][1] + p[263][1]) / 2)
        self.forehead = (float(self.nose[0]), (self.eye_y + float(self.top[1])) / 2)
        cl, cr = p[234], p[454]
        self.turn_signed = float((self.nose[0] - cl[0]) / max(cr[0] - cl[0], 1e-3) - 0.5)
        self.bs = {c.category_name: c.score for c in (blendshapes or [])}

    def b(self, name):
        return self.bs.get(name, 0.0)


class Hand:
    def __init__(self, lms, W, H):
        p = np.array([[l.x * W, l.y * H] for l in lms], np.float32)
        self.pts = p
        self.palm = p[[0, 5, 9, 13, 17]].mean(0)
        self.thumb, self.index, self.middle = p[4], p[8], p[12]
        d = p[9] - p[0]
        self.horizontal = abs(d[0]) > 1.5 * abs(d[1])
        self.vertical = abs(d[1]) > 1.5 * abs(d[0])
        # provisional extension (recomputed in decide() from calibrated thresholds)
        self.ext = [dist(p[0], p[t]) > 1.2 * dist(p[0], p[t - 2]) for t in (8, 12, 16, 20)]
        self.open = sum(self.ext) >= 3
        self.middle_only = self.ext[1] and not (self.ext[0] or self.ext[2] or self.ext[3])
        self.scale = dist(p[0], p[9])


class Body:
    """Upper-body pose: shoulders 11/12, elbows 13/14, wrists 15/16."""

    def __init__(self, lms, W, H):
        p = np.array([[l.x * W, l.y * H] for l in lms], np.float32)
        self.shoulders, self.elbows, self.wrists = p[[11, 12]], p[[13, 14]], p[[15, 16]]
        vis = [getattr(lms[i], "visibility", 1.0) for i in (11, 12, 13, 14)]
        self.seen = min(vis) > 0.5
        shoulder_y = float(self.shoulders[:, 1].mean())
        self.elbows_up = self.seen and bool((self.elbows[:, 1] < shoulder_y).all())


def measure(face, base):
    """Expression channels, raw and in sigma above your own neutral."""
    zpair = lambda n: (base.z(n + "Left", face.b(n + "Left")) + base.z(n + "Right", face.b(n + "Right"))) / 2
    pair = lambda n: (face.b(n + "Left") + face.b(n + "Right")) / 2
    return {
        "jaw": face.b("jawOpen"), "z_jaw": base.z("jawOpen", face.b("jawOpen")),
        "squint": max(pair("eyeSquint"), pair("eyeBlink")),
        "z_squint": max(zpair("eyeSquint"), zpair("eyeBlink")),
        "turn": abs(face.turn_signed - base.neutral_turn),
    }


def over(key, m, zkey, rawkey):
    """Sigma above your neutral AND a raw floor, so a tiny sigma can't become a hair trigger."""
    return m[zkey] >= Z[key] and m[rawkey] >= FLOOR[key]


def decide(face, hands, body, m, base=None):
    """Return (pose or None, debug dict)."""
    d = {"hands": len(hands)}
    if face is None:
        return None, d

    # ---- pull calibrated hand stats (or defaults) ----
    H_ = base.hands if base and base.hands else {}
    ext_ratio    = H_.get("ext_ratio",    HAND_DEFAULTS["ext_ratio"])
    curl_ratio   = H_.get("curl_ratio",   HAND_DEFAULTS["curl_ratio"])
    palm_open_min = H_.get("palm_open_min", HAND_DEFAULTS["palm_open_min"])
    point_dy     = H_.get("point_dy",     HAND_DEFAULTS["point_dy"])
    point_dx     = H_.get("point_dx",     HAND_DEFAULTS["point_dx"])
    thumb_gap    = H_.get("thumb_index_gap", HAND_DEFAULTS["thumb_index_gap"])

    fw = face.w
    fh = face.h
    near = lambda a, b, k: dist(a, b) < k * fw

    # recompute per-hand ext with learned thresholds
    for h in hands:
        d0 = max(dist(h.pts[0], h.pts[9]), 1e-3)
        thresh = [0.5 * (ext_ratio[i] + curl_ratio[i]) for i in range(4)]
        h.ext = [dist(h.pts[0], h.pts[t]) / max(dist(h.pts[0], h.pts[t - 2]), 1e-3) > thresh[i]
                 for i, t in enumerate((8, 12, 16, 20))]
        h.open = sum(h.ext) >= palm_open_min
        h.middle_only = h.ext[1] and not (h.ext[0] or h.ext[2] or h.ext[3])
        h.scale = d0

    screaming  = over("scream_jaw", m, "z_jaw", "jaw")
    mouth_open = m["jaw"] >= 0.10
    damn_jaw   = m["jaw"] >= 0.56          # Chris Tucker "DAMN!" — raw jaw drop

    def raised(h):
        return h.palm[1] < face.top[1] + 0.15 * fh or h.palm[1] < face.eye_y

    def palm_open(h):
        return sum(h.ext) >= palm_open_min

    def palm_up(h):
        if sum(h.ext) < 3:
            return False
        return h.pts[[8, 12, 16, 20]][:, 1].mean() < h.palm[1] - 0.3 * h.scale

    def joined(a, b):
        return dist(a.palm, b.palm) < 0.35 * fw and (
            dist(a.index, b.index) < 0.25 * fw
            or dist(a.pts[[8, 12, 16, 20]].mean(0), b.pts[[8, 12, 16, 20]].mean(0)) < 0.20 * fw
        )

    def pointing(h):
        return h.ext[0] and not h.ext[1] and not h.ext[2] and not h.ext[3]

    def index_out(h):
        # looser: index extended, and the middle OR ring is curled (pinky free)
        return h.ext[0] and not (h.ext[1] and h.ext[2])

    def point_at_screen(h):
        if not index_out(h):
            return False
        dy = (h.palm[1] - h.index[1]) / max(h.scale, 1e-3)
        dx = abs(h.index[0] - h.palm[0]) / max(h.scale, 1e-3)
        return dy >= 0.5 * point_dy and dx <= 1.5 * point_dx

    fx0, fy0, fx1, fy1 = face.box
    right_side_forehead = np.array([fx0 + 0.35 * (fx1 - fx0),
                                    fy0 + 0.25 * (fy1 - fy0)], np.float32)

    elbows_up = bool(body and body.elbows_up)
    d.update(m, elbows_up=elbows_up)

    # ---------------- FACE-ONLY POSES ----------------
    # friday: Chris Tucker "DAMN!" — pure jaw drop, no hands
    if damn_jaw:
        d["_reason"] = "jaw>=0.56 -> friday"
        return "friday", d

    # ---------------- TWO-HAND POSES ----------------
    if len(hands) >= 2:
        a, b = hands[0], hands[1]

        # middle_finger: both hands joined/clasped (David Schwimmer)
        if joined(a, b):
            d["_reason"] = "hands joined -> middle_finger"
            return "middle_finger", d

        # time_out: T gesture
        for top, under in ((a, b), (b, a)):
            if top.horizontal and under.vertical and top.palm[1] < under.palm[1] \
                    and near(under.middle, top.palm, 0.6):
                return "time_out", d

        # heart: index + thumb tips touch
        if near(a.index, b.index, thumb_gap) and near(a.thumb, b.thumb, thumb_gap) \
                and (a.index[1] + b.index[1]) < (a.thumb[1] + b.thumb[1]):
            return "heart", d

        # absolute_cinema: both hands raised, palms open, spread apart, above eyes
        if raised(a) and raised(b) and palm_open(a) and palm_open(b) \
                and not near(a.palm, b.palm, 0.5) \
                and (a.palm[1] + b.palm[1]) / 2 < face.eye_y:
            return "absolute_cinema", d

        # crashing_out: both hands on head + screaming
        on_head = lambda h: (h.palm[1] < face.eye_y and abs(h.palm[0] - face.nose[0]) < 1.1 * fw
                             and h.palm[1] > face.top[1] - 0.8 * fh)
        if on_head(a) and on_head(b) and screaming:
            return "crashing_out", d

        # the_office with two hands: jaw open + one palm-up hand near the face
        if m["jaw"] >= 0.30 and (palm_up(a) or palm_up(b)):
            for h in (a, b):
                if palm_up(h) and abs(h.palm[0] - face.nose[0]) < 1.5 * fw:
                    return "the_office", d

    # ---------------- ONE-HAND / BODY POSES ----------------
    near_head = lambda h: abs(h.palm[0] - face.nose[0]) < 1.3 * fw and h.palm[1] < face.eye_y + 0.3 * fh
    if elbows_up and hands and all(near_head(h) for h in hands):
        return ("crashing_out" if screaming else "friday"), d

    for h in hands:
        # the_office: jaw >= 0.30 + palm-up hand near the face
        if m["jaw"] >= 0.30 and palm_up(h) \
                and abs(h.palm[0] - face.nose[0]) < 1.5 * fw:
            return "the_office", d

        # think_about_it: one hand up + head turn >= 0.25
        if m["turn"] >= 0.25 and raised(h):
            return "think_about_it", d

        # lemme_think: index on chin + mouth open
        if index_out(h) and dist(h.index, face.chin) < 0.30 * fw \
                and dist(h.index, face.chin) < dist(h.index, face.mouth) \
                and mouth_open:
            return "lemme_think", d

        # stop_it: open palm up beside the head
        if h.open and h.palm[1] < face.nose[1] and abs(h.palm[0] - face.nose[0]) > 0.8 * fw:
            return "stop_it", d

        # excited: finger pointing toward the screen/camera
        if point_at_screen(h):
            return "excited", d

        # excited fallback: index out, hand near the face, index above palm
        if index_out(h) and h.index[1] < h.palm[1] \
                and dist(h.palm, np.array(face.center)) < 1.5 * fw:
            return "excited", d

    return None, d


def draw_hud(img, shown, raw, d, face, hands, body, base):
    if face:
        x0, y0, x1, y1 = face.box
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
        cv2.circle(img, (int(face.forehead[0]), int(face.forehead[1])), 4, (255, 0, 255), -1)
    for h in hands:
        cv2.circle(img, (int(h.palm[0]), int(h.palm[1])), 6, (0, 200, 255), -1)
    if body and body.seen:
        for pt in np.vstack([body.shoulders, body.elbows]):
            cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (255, 120, 0), -1)
    g = d.get
    hinfo = base.hands.get("hand_scale")
    lines = [
        (f"showing: {shown or '-'}   raw: {raw or '-'}   hands: {g('hands', 0)}"
         f"   elbows up: {'Y' if g('elbows_up') else 'n'}", (0, 255, 0)),
        (f"jaw {g('jaw', 0):.2f} (friday>=0.56, office>=0.30)   "
         f"turn {g('turn', 0):.2f} (think>=0.25)   "
         f"z_jaw {g('z_jaw', 0):+.1f}s   squint {g('z_squint', 0):+.1f}s",
         (0, 255, 0)),
        (f"hand calib: {'yes' if hinfo else 'default'}  "
         f"open>={base.hands.get('palm_open_min', 4)}  "
         f"pt_dy>{base.hands.get('point_dy', 0.5):.2f}  "
         f"pt_dx>{base.hands.get('point_dx', 0.6):.2f}", (0, 255, 0)),
        (("NOT CALIBRATED - generic baseline, everything is harder to trigger. press 'c'"
          if base.generic else
          f"calibrated {base.made} on {base.samples} frames   (s = sigma above your neutral)"),
         (0, 140, 255) if base.generic else (200, 200, 200)),
        (f"keys: q quit  d hud  c recalibrate face  {TEST_KEYS} test poses", (0, 255, 0)),
    ]
    for i, (t, colour) in enumerate(lines):
        y = 24 + 22 * i
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if 0 is your iPhone)")
    ap.add_argument("--calibrate", action="store_true", help="learn your neutral face AND hands, save, and exit")
    ap.add_argument("--calibrate-hands", action="store_true", help="run only the hand pass and merge into calibration.json")
    ap.add_argument("--no-calibration", action="store_true", help="ignore calibration.json; use the generic baseline")
    ap.add_argument("--no-vcam", action="store_true", help="preview only; don't start the virtual camera")
    ap.add_argument("--skip-check", action="store_true", help="skip the MediaPipe startup check")
    ap.add_argument("--size", default="1280x720", help="capture size, e.g. 1280x720 or 640x480 (lower = faster)")
    ap.add_argument("--no-flip", action="store_true", help="don't mirror the image")
    args = ap.parse_args()

    calib_path = os.path.join(HERE, CALIB_FILE)
    base = Baseline() if args.no_calibration else Baseline.load(calib_path)
    if base.generic and not (args.calibrate or args.calibrate_hands) and not args.no_calibration:
        print(f"No usable {CALIB_FILE}. Running on the generic baseline - everything is harder to\n"
              f"trigger than it should be. Run:  python {os.path.basename(__file__)} --calibrate")

    model_paths = ensure_models()
    if not args.skip_check:
        preflight(model_paths["face_landmarker.task"])

    cap = cv2.VideoCapture(args.camera)
    if cap.isOpened() and "x" in args.size:
        w, h = args.size.lower().split("x")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))
    ok, frame = False, None
    if cap.isOpened():
        for _ in range(5):
            ok, frame = cap.read()
            if not ok:
                break
    if not ok:
        sys.exit(f"Could not read from camera {args.camera}.\n"
                 "  - try --camera 1\n"
                 "  - System Settings > Privacy & Security > Camera: allow your terminal app, then re-run")
    H, W = frame.shape[:2]
    print(f"Camera {args.camera}: {W}x{H}")

    clock = Clock()
    window = "meme reaction ai  (q quit, d HUD, c recalibrate face)"

    if args.calibrate or args.calibrate_hands:
        face_det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["face_landmarker.task"]),
            running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True))
        hand_det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["hand_landmarker.task"]),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        try:
            if args.calibrate:
                new = run_calibration(cap, face_det, clock, args, W, H, window)
                if new is None:
                    sys.exit(1)
            else:  # hands-only: keep existing face calibration
                new = Baseline.load(calib_path)
                if new.generic:
                    print("No face calibration yet - run --calibrate first.")
                    sys.exit(1)
            learned = run_hand_calibration(cap, face_det, hand_det, clock, args, W, H, window)
            new.hands.update(learned)
            new.save(calib_path)
            print(f"Saved {CALIB_FILE} (face + hands). Now run:  python {os.path.basename(__file__)}")
        finally:
            face_det.close()
            hand_det.close()
            cap.release()
            cv2.destroyAllWindows()
        return

    print("Assets:")
    assets = {pose: load_asset(pose) for pose in POSES}

    vcam = None
    if not args.no_vcam:
        try:
            import pyvirtualcam
            vcam = pyvirtualcam.Camera(width=W, height=H, fps=30, fmt=pyvirtualcam.PixelFormat.BGR)
            print(f"Virtual camera: '{vcam.device}'  <- pick this camera in Zoom / Meet")
        except Exception as e:
            print(f"Virtual camera unavailable ({e}). Preview-only.")

    face_det, hand_det, pose_det = build_detectors(model_paths)
    shown, hold, show_hud = None, 0, True
    arm = {p: 0 for p in POSES}
    shown_since = 0.0
    forced, forced_until = None, 0.0
    sm_center, sm_h = np.array([W / 2, H / 2], np.float32), H * 0.45
    print(f"Running. Focus the preview window: q quit, d HUD, c recalibrate face, {TEST_KEYS} test a pose")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped returning frames.")
                break
            if frame.shape[0] != H or frame.shape[1] != W:
                frame = cv2.resize(frame, (W, H))
            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            ts = clock.next()
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            fr = face_det.detect_for_video(mp_img, ts)
            hr = hand_det.detect_for_video(mp_img, ts)
            pr = pose_det.detect_for_video(mp_img, ts)
            face = Face(fr.face_landmarks[0], fr.face_blendshapes[0] if fr.face_blendshapes else None, W, H) \
                if fr.face_landmarks else None
            hands = [Hand(h, W, H) for h in hr.hand_landmarks]
            body = Body(pr.pose_landmarks[0], W, H) if pr.pose_landmarks else None

            m = measure(face, base) if face is not None else {}
            raw, dbg = decide(face, hands, body, m, base)

            fired = None
            for p in POSES:
                arm[p] = arm[p] + 1 if raw == p else 0
                if raw == p and arm[p] >= ARM.get(p, 3):
                    fired = p
            now = time.monotonic()
            if forced and now < forced_until:
                fired = forced
            if fired:
                if fired != shown:
                    shown_since = now
                shown, hold = fired, HOLD_FRAMES
            elif hold > 0:
                hold -= 1
            else:
                shown = None

            if face is not None:
                sm_center = 0.7 * sm_center + 0.3 * np.array(face.center, np.float32)
                sm_h = 0.7 * sm_h + 0.3 * face.h * FACE_SCALE

            if shown:
                asset = assets[shown]
                idx = asset.frame_at(int((now - shown_since) * 1000))
                h = int(min(sm_h, H * 0.98, (W * 0.98) / asset.aspect)) // 8 * 8
                sprite = asset.scaled(idx, max(h, 8))
                sh, sw = sprite.shape[:2]
                overlay(frame, sprite, int(sm_center[0] - sw / 2), int(sm_center[1] - sh / 2 - 0.05 * sh))

            if vcam:
                vcam.send(frame)
                vcam.sleep_until_next_frame()

            preview = frame
            if show_hud:
                preview = frame.copy()
                draw_hud(preview, shown, raw, dbg, face, hands, body, base)
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                show_hud = not show_hud
            elif key == ord("c"):
                new = run_calibration(cap, face_det, clock, args, W, H, window)
                if new is not None:
                    new.hands = base.hands  # keep hand calib across face recalibrations
                    base = new
                    base.save(calib_path)
                    print(f"Saved {CALIB_FILE}.")
                shown, hold = None, 0
                arm = {p: 0 for p in POSES}
            elif 0 < key < 256 and chr(key) in TEST_KEYS:
                forced, forced_until = POSES[TEST_KEYS.index(chr(key))], now + 2.0
    finally:
        cap.release()
        face_det.close()
        hand_det.close()
        pose_det.close()
        if vcam:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()