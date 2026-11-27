
# MemeReaction

**Turn your facial expressions and hand gestures into hilarious meme reactions — in real time!**

MemeReaction is a Python-based AI webcam application that detects your facial expressions, hand gestures, and body movements, then overlays matching memes on your face. The overlay automatically follows your face as you move.

Use it for fun during video calls, online meetings, or just to experiment with real-time computer vision.

## Features

- **Real-time Face Detection:** Tracks facial landmarks using MediaPipe.
- **Expression Recognition:** Detects facial expressions such as surprise, disgust, and tongue-out gestures.
- **Hand Gesture Detection:** Recognizes different hand positions and gestures.
- **AI-Powered Calibration:** Learns your neutral facial expression to improve detection accuracy.
- **Dynamic Meme Overlays:** Places memes over your face and follows your movements.
- **Animated GIF Support:** Supports JPEG, PNG, and animated GIF overlays.
- **Virtual Camera Integration:** Share your meme reactions through Zoom, Google Meet, Microsoft Teams, Discord, and OBS.
- **Custom Memes:** Replace existing images or add your own reactions.

## Available Reactions

MemeReaction currently supports 14 reactions:

| Reaction | Gesture |
|---|---|
| Time Out | Referee T gesture |
| Heart | Heart hands |
| Cover Nose | Both hands covering nose and mouth |
| Crashing Out | Both hands on head, mouth open |
| Dance | Both hands behind head |
| Nose Closed | Pinching your nose |
| Flirty | Index finger on lips |
| Hand Up | Open palm beside head |
| Tongue Out | Tongue out, mouth open |
| Open Mouth | Jaw dropped |
| Disgusted | Scrunched nose or frown |
| Talking to Wall | Gesturing away with hands |
| Suspicious | Head turned with squint |
| Spin | Moving completely out of frame |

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

macOS / Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running MemeReaction

### Step 1: Calibrate your face

Run the calibration process once:

```bash
python meme_reaction_ai.py --calibrate
```

Keep a neutral facial expression for approximately seven seconds.

This records your resting facial expression values and creates `calibration.json`.

### Step 2: Start MemeReaction

For webcam preview only:

```bash
python meme_reaction_ai.py --no-vcam
```

For preview with virtual camera:

```bash
python meme_reaction_ai.py
```

The application downloads its required MediaPipe models automatically on the first run.

## Keyboard Controls

| Key | Action |
|---|---|
| Q | Quit application |
| D | Toggle HUD |
| C | Recalibrate facial expressions |
| 1–9, 0, -, =, [, ] | Test individual reactions |

## 📹 Using MemeReaction in Video Meetings

MemeReaction can publish your webcam feed through a virtual camera.

### macOS Setup

1. Download and install [OBS Studio](https://obsproject.com/).
2. Open OBS Studio once and quit it.
3. Start MemeReaction:

```bash
python meme_reaction_ai.py
```

4. Open Zoom, Google Meet, Microsoft Teams, or Discord.
5. Navigate to the application's video settings.
6. Select **OBS Virtual Camera** as your camera.

Start MemeReaction before opening your meeting application so that the virtual camera is detected.

## Customizing Memes

All meme images are stored inside:

```text
assets/
```

Replace an existing meme by adding a new image with the corresponding reaction name.

Examples:

```text
assets/
├── heart.png
├── spin.gif
├── disgusted.jpeg
└── open_mouth.png
```

Supported formats:

- JPEG
- PNG
- Animated GIF

Transparent PNG images are supported, and animated GIF timing is preserved.

## ➕ Adding New Reactions

To introduce a new reaction:

1. Add the corresponding image to `assets/`.
2. Add its name to the `POSES` list in `meme_reaction_ai.py`.
3. Add the gesture detection conditions inside `decide()`.
4. Adjust detection thresholds and activation frames.
5. Test the reaction using the HUD.

## How It Works

MemeReaction follows a real-time computer vision pipeline:

1. **Camera Input:** Captures webcam frames.
2. **Face Detection:** Extracts facial landmarks and expression blendshapes.
3. **Hand Detection:** Tracks hand landmarks and gestures.
4. **Body Detection:** Measures upper-body movements.
5. **Expression Calibration:** Establishes your neutral facial expression baseline.
6. **Reaction Classification:** Matches detected gestures to predefined reactions.
7. **Meme Overlay:** Places and scales the selected meme over your face.

### Personalized Expression Calibration

Instead of relying entirely on fixed facial-expression thresholds, the calibrated version measures your neutral face first.

It then calculates how much each expression differs from your personal baseline using a statistical Z-score.

This helps make expression detection more adaptable to different faces.

## Project Structure

```text
MemeReaction/
│
├── assets/                  # Meme images and GIFs
├── models/                  # MediaPipe models
├── venv/                    # Python virtual environment
│
├── meme_reaction.py         # Original fixed-threshold version
├── meme_reaction_ai.py      # Calibrated version
├── requirements.txt         # Python dependencies
├── calibration.json         # Personal calibration data
├── README.md                # Project documentation
└── LICENSE                  # MIT License
```

## Notes

- Calibration is recommended before using the application.
- `calibration.json` contains personal facial calibration data and should not be shared publicly.
- Virtual camera support requires an appropriate camera backend.
- Test reactions before using MemeReaction in professional meetings.
- Keep the original dependency pins to avoid MediaPipe and OpenCV compatibility issues.

## License

This project is distributed under the MIT License.

## About

**MemeReaction — Because your facial expressions deserve their own memes!**
