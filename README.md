# Carl Humanoid Head

Computer-side code for tracking and interacting with Carl, a 3D-printed, Arduino-based servo robot head. Carl turns to face people, makes eye contact, and holds spoken conversations through ChatGPT.

A PyQt5 desktop app runs face tracking on a webcam feed and sends commands to an Arduino Uno R4 over serial. The Arduino handles smoothing, deadband, and the servo motion.

## Features

- **Face tracking:** OpenCV Haar cascade detection with persistent face IDs, so each person keeps a stable number across frames.
- **Target selection:** Auto mode (largest face, closest to center, or sticky lock-on) or Manual mode, where you click a numbered face to follow it.
- **Eye contact:** Face offsets are sent as `x,y` coordinates, and the eyes follow the target.
- **Neck control:** Python-driven closed-loop neck turning keeps the face horizontally centered.
- **Voice assistant:** Hold-to-talk speech goes through OpenAI speech-to-text, chat, and text-to-speech. The mouth opens and closes in sync with the audio.
- **Serial console:** Live log of Arduino output plus a raw command box for debugging.

## How it works

```
Webcam -> OpenCV Haar cascade -> face offset (x, y) -> pyserial -> Arduino Uno R4 -> servos
Mic -> OpenAI STT -> ChatGPT -> OpenAI TTS -> speakers + MOUTH_OPEN / MOUTH_CLOSE
```

### Serial protocol

| Command | Effect |
| --- | --- |
| `SYSTEM_ON` / `SYSTEM_OFF` | Enable or disable the system and open or close the eyes |
| `MOUTH_OPEN` / `MOUTH_CLOSE` | Move the mouth |
| `<x>,<y>` | Face offset from frame center (x in [-640, 640], y in [-360, 360]) |
| `NECK,<angle>` | Set the neck servo angle (0 to 180) |

## Setup

```bash
pip install pyqt5 opencv-python pyserial numpy sounddevice openai
export OPENAI_API_KEY="your-key-here"
python main.py
```

The voice assistant is optional. Without `sounddevice`, `openai`, or an API key, the Talk button is disabled and tracking still works.

## Usage

1. Select the Arduino's serial port and click **Connect**.
2. Pick a camera and click **Start Camera**.
3. Turn on **Face Tracking** to power the system and start following faces.
4. Hold **Hold to Talk** to speak with Carl.

## Configuration

Tuning constants sit at the top of the script: camera resolution (must match the Arduino's constants), neck gain and deadband, detection scale, and the OpenAI model names, voice, and system prompt.

## Hardware

- 3D-printed head with servo-driven eyes, mouth, and neck
- Arduino Uno R4
- USB webcam and microphone
