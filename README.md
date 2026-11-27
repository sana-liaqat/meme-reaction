
# MemeReaction

**Turn your facial expressions and hand gestures into hilarious meme reactions — in real time!**

MemeReaction is a Python-based AI webcam application that detects your facial expressions, hand gestures, and body movements, then overlays matching memes on your face. The overlay automatically follows your face as you move.

Use it for fun during video calls, online meetings, or just to experiment with real-time computer vision.

## Features

- **Real-time Face Detection:** Tracks facial landmarks using MediaPipe.
- **Expression Recognition:** Detects facial expressions such as jaw drop, squint, and head turn.
- **Hand Gesture Detection:** Recognizes one-hand and two-hand gestures, calibrated to your hand.
- **AI-Powered Calibration:** Learns your neutral facial expression and hand geometry (finger extension ratios, pointing direction, and palm size) to improve detection accuracy.
- **Dynamic Meme Overlays:** Places memes over your face and follows your movements.
- **Animated GIF Support:** Supports JPEG, PNG, and animated GIF overlays.
- **Virtual Camera Integration:** Share your meme reactions through Zoom, Google Meet, Microsoft Teams, Discord, and OBS.
- **Custom Memes:** Replace existing images or add your own reactions.

## Available Reactions

MemeReaction currently supports 11 reactions:

| Reaction | Gesture |
|---|---|
| Time Out | Referee "T" with both hands (one horizontal, one vertical) |
| Heart | Heart hands — index tips and thumb tips touching |
| Absolute Cinema | Both hands raised, palms open, spread apart, above eye level |
| Crashing Out | Both hands on head + mouth wide open (screaming) |
| Middle Finger | Both hands joined together, palms clasped (David Schwimmer) |
| Excited | Index finger pointing toward the screen / camera |
| Friday | Chris Tucker "DAMN!" — jaw drop ≥ 0.56 (no hands needed) |
| Lemme Think | Index finger on chin + mouth open |
| Stop It | Open palm held up beside your head |
| The Office | Jaw ≥ 0.30 + a palm-up hand raised near the face |
| Think About It | One hand raised + head turn ≥ 0.25 |

## Technologies

- Python 3.11 / 3.12
- OpenCV
- MediaPipe
- NumPy
- Pillow
- Computer Vision
- Facial Landmark Detection
- Gesture Recognition

## Requirements

- macOS, Windows, or Linux
- Python 3.11 or 3.12
- Webcam
- Working internet connection for the initial model downloads
- OBS Studio for virtual camera functionality

**Important:** Keep the dependency versions in `requirements.txt` unchanged unless you have tested compatibility. MediaPipe 0.10.21 requires compatible NumPy and OpenCV versions.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd MemeReaction
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the environment

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running MemeReaction

### Step 1: Calibrate your face and hands

Run the calibration process once:

```bash
python meme_reaction_ai.py --calibrate
```

This runs two calibration passes.

**Face calibration (~7 seconds):**

Sit still, hold a bored/neutral face, and look at the camera. Don't talk, smile, furrow your brow, or frown. Blinking is fine.

**Hand calibration (4 prompts, ~3 seconds each):**

1. Hold a flat open palm to the camera, fingers spread.
2. Make a fist, fingers fully curled.
3. Point your index finger at the camera.
4. Make a heart shape with both hands.

Follow the on-screen prompts. This writes `calibration.json` next to the script.

If you only want to recalibrate your hands (e.g. you moved to a different camera distance), run:

```bash
python meme_reaction_ai.py --calibrate-hands
```

This keeps your existing face calibration and only relearns the hand stats.

To skip calibration entirely and use the generic baseline (not recommended — reactions will be harder to trigger):

```bash
python meme_reaction_ai.py --no-calibration
```

### Step 2: Start MemeReaction

**For webcam preview only:**

```bash
python meme_reaction_ai.py --no-vcam
```

**For preview with virtual camera:**

```bash
python meme_reaction_ai.py
```

The application downloads its required MediaPipe models automatically on the first run.

### Optional Flags

| Flag | Effect |
|---|---|
| `--camera N` | Use webcam index N (try 1 if 0 is your iPhone / Continuity Camera) |
| `--size 1280x720` | Capture size. Lower (e.g. 640x480) is faster |
| `--no-flip` | Don't mirror the preview |
| `--skip-check` | Skip the MediaPipe startup check |

## Keyboard Controls

| Key | Action |
|---|---|
| Q | Quit application |
| D | Toggle HUD |
| C | Recalibrate face (keeps hand calibration) |
| 1–9, 0, - | Force-show individual reactions for 2 seconds |

## 📹 Using MemeReaction in Video Meetings

MemeReaction can publish your webcam feed through a virtual camera.

### macOS Setup

1. Download and install OBS Studio.
2. Open OBS Studio once and quit it.
3. Start MemeReaction:

   ```bash
   python meme_reaction_ai.py
   ```

4. Open Zoom, Google Meet, Microsoft Teams, or Discord.
5. Navigate to the application's video settings.
6. Select **OBS Virtual Camera** as your camera.

Start MemeReaction before opening your meeting application so that the virtual camera is detected.

### Windows / Linux

Use OBS Virtual Camera or a compatible virtual camera backend. MemeReaction uses `pyvirtualcam`, which supports OBS Virtual Camera on all three platforms.

## Customizing Memes

All meme images are stored inside:

```text
assets/
```

Replace an existing meme by adding a new image with the corresponding file name from `ASSET_FILES` in `meme_reaction_ai.py`.

**Examples:**

```text
assets/
├── time_out.jpeg
├── heart.jpeg
├── absolute_cinema.png
├── crashing_out.jpeg
├── David Schwimmer Middle Finger GIF.gif
├── Excited Season 1 GIF by The Office.gif
├── Its Friday GIF by HBO Max.gif
├── Lemme Think GIF.gif
├── Stop It Get Some Help GIF.gif
├── The Office GIF.gif
└── Think About It GIF by Identity.gif
```

**Supported formats:**

- JPEG
- PNG
- Animated GIF

Transparent PNG images are supported, and animated GIF timing is preserved.

If you rename a file, update the matching entry in `ASSET_FILES`. The loader also falls back to `<pose>.ext` or `*_<pose>.ext` inside `assets/`.

## ➕ Adding New Reactions

To introduce a new reaction:

1. Add the corresponding image to `assets/` and map it in `ASSET_FILES`.
2. Add its name to the `POSES` list in `meme_reaction_ai.py`.
3. Add the gesture detection conditions inside `decide()`.
4. Adjust detection thresholds (`Z`, `FLOOR`, `T`) and the debounce value in `ARM`.
5. If the new pose needs new hand geometry, extend `HandCollector` and `HAND_PROMPTS` so it gets calibrated.
6. Test the reaction using the HUD (`D`) and the force-show keys.

## How It Works

MemeReaction follows a real-time computer vision pipeline:

1. **Camera Input:** Captures webcam frames.
2. **Face Detection:** Extracts facial landmarks and expression blendshapes.
3. **Hand Detection:** Tracks hand landmarks and gestures.
4. **Body Detection:** Measures upper-body movements (shoulders, elbows).
5. **Calibration:** Establishes your neutral facial expression and your own hand geometry.
6. **Reaction Classification:** Matches detected gestures to predefined reactions.
7. **Meme Overlay:** Places and scales the selected meme over your face.

## Personalized Calibration

Instead of relying entirely on fixed thresholds, the calibrated version learns from you.

**Face:**

It measures your neutral face first, then calculates how far each expression differs from your personal baseline using a statistical Z-score. This makes expression detection adapt to different faces and lighting.

**Hands:**

It learns your hand scale, finger extension ratios (extended vs. curled), pointing geometry, and thumb–index gap. Gesture detection then works at different camera distances and with your hand proportions.

The result is written to `calibration.json` with a version field so stale calibrations are ignored after updates.

## HUD and Tuning

Press `D` to toggle the HUD. It shows, live:

- `jaw` (raw blendshape) and its `z_jaw` (sigma above your neutral), with the thresholds `friday >= 0.56` and `office >= 0.30` inline.
- `turn` (head turn) with the `think >= 0.25` threshold inline.
- Hand-calibration status (`yes/default`), your learned `palm_open_min`, `point_dy`, and `point_dx`.
- Whether elbows are up and how many hands are detected.

If a reaction fires too easily or not at all, tune the thresholds in `Z`, `FLOOR`, `T`, and `ARM` at the top of `meme_reaction_ai.py` and watch the HUD values change.

## Project Structure

```text
MemeReaction/
│
├── assets/                  # Meme images and GIFs
├── models/                  # MediaPipe models (auto-downloaded)
├── venv/                    # Python virtual environment
│
├── meme_reaction_ai.py      # Calibrated version (face + hands)
├── requirements.txt         # Python dependencies
├── calibration.json         # Personal calibration data (face + hands)
├── README.md                # Project documentation
└── LICENSE                  # MIT License
```

## Troubleshooting

| Problem | Fix |
|---|---|
| MediaPipe cannot start a detector here | You likely have a newer MediaPipe. Reinstall the pinned set: `pip install "mediapipe==0.10.21" "numpy<2" "opencv-python<5" "opencv-contrib-python<5"` |
| Could not read from camera 0 | Try `--camera 1`. On macOS: System Settings → Privacy & Security → Camera → allow your terminal. |
| NO FACE during calibration | Light your face from the front and sit head-and-shoulders in frame. |
| Reactions hard to trigger | You probably skipped calibration. Run `--calibrate`. Then use the HUD to check the Z-scores. |
| Hand gestures misfire | Rerun `--calibrate-hands` at your normal camera distance with the four prompts done cleanly. |
| Virtual camera not showing in Zoom/Meet | Start MemeReaction before opening the meeting app. On macOS, install OBS once and quit it so the virtual camera driver is registered. |

## Notes

- Calibration is recommended before using the application.
- `calibration.json` contains personal facial and hand calibration data and should not be shared publicly.
- Virtual camera support requires an appropriate camera backend.
- Test reactions before using MemeReaction in professional meetings.
- Keep the original dependency pins to avoid MediaPipe and OpenCV compatibility issues.
- HUD values are the fastest way to tune thresholds: if a reaction never fires, the relevant Z-score is below its `Z[...]` value.

## License

This project is distributed under the MIT License.

## About

**MemeReaction — Because your facial expressions deserve their own memes!**
