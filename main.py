#!/usr/bin/env python3
"""
Face-tracking control app for the Arduino Uno R4 servo head.

Protocol (matches the Arduino sketch):
  - "SYSTEM_ON"  / "SYSTEM_OFF"          -> enable/disable + open/close eyes
  - "MOUTH_OPEN" / "MOUTH_CLOSE"
  - "<xDist>,<yDist>\n"                  -> face offset, two floats
        xDist in [-640, 640]  (== [-CAMERA_X_HALF_RES, CAMERA_X_HALF_RES])
        yDist in [-360, 360]  (== [-CAMERA_Y_HALF_RES, CAMERA_Y_HALF_RES])
        xDist > 0 -> face is right of frame center
        yDist > 0 -> face is below frame center
  Arduino owns smoothing, deadband, and the 2 s recenter timeout, so this app
  simply stops sending coords when no face is visible and lets the timeout fire.

Deps:  pip install pyqt5 opencv-python pyserial numpy
"""

import io
import os
import re
import sys
import time
import wave

import cv2
import numpy as np
import serial
import serial.tools.list_ports

try:
    import sounddevice as sd
    HAVE_SD = True
except Exception:
    HAVE_SD = False

try:
    from openai import OpenAI
    HAVE_OPENAI = True
except Exception:
    HAVE_OPENAI = False

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QComboBox, QCheckBox,
    QSpinBox, QTextEdit, QLineEdit, QHBoxLayout, QVBoxLayout, QGridLayout,
    QGroupBox, QSizePolicy, QScrollArea,
)

# --- must match the Arduino's CAMERA_* constants -----------------------------
CAM_W = 1280
CAM_H = 720
# CAM_W = 640
# CAM_H = 360
X_HALF = CAM_W / 2.0   # 640
Y_HALF = CAM_H / 2.0   # 360

BAUD = 115200
SEND_INTERVAL_S = 0.03          # ~33 Hz cap on tracking packets
DETECT_SCALE = 0.5              # run Haar on a downscaled gray frame for speed
MATCH_FRAC = 0.18              # ID match radius, as a fraction of frame width
MAX_MISSING = 20              # frames an ID survives without a detection (~0.7 s)
MIN_HITS = 3                 # frames a face must persist before it earns an ID

# --- voice assistant (OpenAI) --- EDIT MODELS HERE (not exposed in the UI)
STT_MODEL = "gpt-4o-mini-transcribe"   # whisper-1 still works; this is newer/cheaper
# TTS_MODEL = "tts-1-hd"                    # tts-1-hd = higher quality; mini-tts deprecated
TTS_MODEL = "gpt-4o-mini-tts"
CHAT_MODEL = "gpt-5.4-nano"            # gpt-5.4-mini / gpt-5.4 are smarter, pricier
TTS_VOICE = "alloy"                    # tts-1 voices: alloy ash coral echo fable
                                       #   onyx nova sage shimmer
MIC_SR = 16000                # mic capture rate (16 kHz mono)
VOICE_HISTORY_MAX = 12        # chat messages kept for context
MOUTH_THRESHOLD = 0.12        # speech envelope level that opens the mouth
TTS_INSTRUCTIONS = (                   # how to speak — honored by gpt-4o-mini-tts only
    "Friendly, upbeat desk-robot voice. Warm and slightly playful. "
    "Speak at a natural conversational pace."
)
VOICE_SYSTEM_PROMPT = (
    "You are the voice of DAVE, a friendly desk robot with a moving head. "
    "Keep replies short and conversational - one to two sentences - because "
    "they are spoken aloud. Do not use markdown, lists, or emoji."
)

# --- neck control (Python-driven; keeps the face horizontally centered) ---
NECK_MIN = 0
NECK_MAX = 180
NECK_CENTER = 90
NECK_GAIN = 4.0            # degrees moved per update at full horizontal offset
NECK_DEADBAND = 0.15      # normalized offset the eyes cover before the neck helps
NECK_SEND_INTERVAL = 0.10  # seconds between NECK commands (~10 Hz)
NECK_INVERT = False       # flip if the neck turns the wrong way

# Serial ports to hide from the dropdown (matched case-insensitively against
# both the device path and its description). Covers the usual macOS noise ports.
PORT_EXCLUDE = (
    "debug-console",        # serial debug console
    "wlan-debug",           # wlan debug
    "bluetooth-incoming",   # bluetooth incoming port
    "bt-audio",            # bt audio + any other bluetooth serial port
)


# ============================================================================
#  Video capture + face detection thread
# ============================================================================
class VideoThread(QThread):
    frame_ready = pyqtSignal(QImage)
    # num_faces, has_target, xDist, yDist  (dists in Arduino coordinate space)
    face_data = pyqtSignal(int, bool, float, float)
    error = pyqtSignal(str)


    def __init__(self, cam_index=0):
        super().__init__()
        self.cam_index = cam_index
        self._running = False
        # live-tweakable from the GUI thread (simple attr reads are GIL-safe)
        self.mirror = True
        self.invert_x = False
        self.invert_y = False
        self.tracking_active = False     # gates detection, overlay, and sending
        self.mode = "auto"               # "auto" or "manual"
        self.auto_strategy = "largest"   # "largest" | "center" | "lock"
        self._manual_click = None        # pending (x, y) pick from the GUI
        self._frame_w = 0
        self._frame_h = 0
        # --- persistent-ID tracker state ---
        self._tracks = []                # list of {id, box, cx, cy, missing, hits}
        self._target_id = None           # the tracked person's stable ID
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._last_t = time.time()
        self._fps = 0.0
        self._frame_count = 0
        self.detect_every = 2  # run Haar every Nth frame; 2 or 3 are good

    # ---- called from the GUI thread -------------------------------------
    def set_manual_click(self, x, y):
        self._manual_click = (x, y)

    def clear_target(self):
        self._target_id = None
        self._manual_click = None

    # ---- persistent-ID tracking -----------------------------------------
    @staticmethod
    def _center(box):
        x, y, w, h = box
        return (x + w / 2.0, y + h / 2.0)

    def _update_tracks(self, dets):
        """Associate this frame's detections with existing IDs (greedy nearest
        centroid), so each face keeps a stable ID across frames."""
        thresh = MATCH_FRAC * (self._frame_w or 1e9)
        det_c = [self._center(b) for b in dets]

        # candidate (distance, track_idx, det_idx) pairs, closest first
        pairs = []
        for ti, t in enumerate(self._tracks):
            for di, c in enumerate(det_c):
                d = ((t["cx"] - c[0]) ** 2 + (t["cy"] - c[1]) ** 2) ** 0.5
                if d <= thresh:
                    pairs.append((d, ti, di))
        pairs.sort(key=lambda p: p[0])

        used_t, used_d = set(), set()
        for d, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            t = self._tracks[ti]
            t["box"] = dets[di]
            t["cx"], t["cy"] = det_c[di]
            t["missing"] = 0
            t["hits"] = min(t["hits"] + 1, MIN_HITS)
            used_t.add(ti)
            used_d.add(di)

        kept = []
        for ti, t in enumerate(self._tracks):
            if ti in used_t:
                kept.append(t)
            else:
                t["missing"] += 1
                if t["missing"] <= MAX_MISSING:
                    kept.append(t)        # keep ID alive through brief dropouts

        # unmatched detections -> new tracks, each given the smallest free ID
        used_ids = {t["id"] for t in kept}
        for di, box in enumerate(dets):
            if di in used_d:
                continue
            nid = 1
            while nid in used_ids:
                nid += 1
            used_ids.add(nid)
            kept.append({"id": nid, "box": box, "cx": det_c[di][0],
                         "cy": det_c[di][1], "missing": 0, "hits": 1})

        self._tracks = kept

    # ---- target selection (operates on stable IDs) ----------------------
    def _select_target(self, visible, cx0, cy0):
        alive = {t["id"] for t in self._tracks}

        # an explicit click always wins: lock onto the face nearest the click
        click = self._manual_click
        if click is not None:
            self._manual_click = None
            if visible:
                t = min(visible, key=lambda t:
                        (t["cx"] - click[0]) ** 2 + (t["cy"] - click[1]) ** 2)
                self._target_id = t["id"]
                return t

        if self.mode == "manual":
            if self._target_id not in alive:
                self._target_id = None            # picked person is gone
                return None
            return next((t for t in visible if t["id"] == self._target_id), None)

        # ---- auto strategies ----
        if not visible:
            return None
        if self.auto_strategy == "center":
            return min(visible, key=lambda t:
                       (t["cx"] - cx0) ** 2 + (t["cy"] - cy0) ** 2)
        if self.auto_strategy == "lock":
            if self._target_id in alive:
                return next((t for t in visible
                             if t["id"] == self._target_id), None)
            t = max(visible, key=lambda t: t["box"][2] * t["box"][3])
            self._target_id = t["id"]             # acquire + remember
            return t
        # default: largest (closest person)
        return max(visible, key=lambda t: t["box"][2] * t["box"][3])

    def run(self):
        cap = cv2.VideoCapture(self.cam_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        if not cap.isOpened():
            self.error.emit(f"Could not open camera index {self.cam_index}")
            return

        self._running = True
        while self._running:
            ok, frame = cap.read()
            if not ok:
                self.msleep(10)
                continue

            if self.mirror:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            self._frame_w, self._frame_h = w, h
            cx0, cy0 = w / 2.0, h / 2.0

            # detection only runs while tracking is active -> no box when off
            # detection only runs while tracking is active -> no box when off.
            # throttled: run Haar every Nth frame, coast on the tracker between.
            if self.tracking_active:
                self._frame_count += 1
                if self._frame_count % self.detect_every == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    small = cv2.resize(gray, (0, 0),
                                       fx=DETECT_SCALE, fy=DETECT_SCALE)
                    inv = 1.0 / DETECT_SCALE
                    faces = []
                    for (fx, fy, fw, fh) in self.cascade.detectMultiScale(
                            small, scaleFactor=1.2, minNeighbors=5,
                            minSize=(48, 48)):
                        faces.append((int(fx * inv), int(fy * inv),
                                      int(fw * inv), int(fh * inv)))
                    self._update_tracks(faces)
                # on skipped frames: don't call _update_tracks at all, so
                # existing tracks keep their box and just age via `missing`
            else:
                self._tracks = []  # reset IDs while tracking is off
                self._frame_count = 0

            # only confirmed faces seen this frame are drawable / selectable
            visible = [t for t in self._tracks
                       if t["missing"] == 0 and t["hits"] >= MIN_HITS]
            target = self._select_target(visible, cx0, cy0)
            has_target = target is not None
            target_id = target["id"] if has_target else None

            # center crosshair always visible
            cv2.drawMarker(frame, (int(cx0), int(cy0)), (0, 200, 255),
                           cv2.MARKER_CROSS, 26, 2)

            x_dist = y_dist = 0.0
            if has_target:
                tcx, tcy = target["cx"], target["cy"]
                x_dist = ((tcx - cx0) / cx0) * X_HALF
                y_dist = ((tcy - cy0) / cy0) * Y_HALF
                if self.invert_x:
                    x_dist = -x_dist
                if self.invert_y:
                    y_dist = -y_dist

            # draw boxes: target green, others dim grey; persistent ID on each
            for t in visible:
                fx, fy, fw, fh = t["box"]
                is_t = t["id"] == target_id
                color = (60, 220, 60) if is_t else (140, 140, 140)
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh),
                              color, 2 if is_t else 1)
                cv2.putText(frame, f"#{t['id']}", (fx + 4, fy + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                if is_t:
                    cv2.circle(frame, (int(t["cx"]), int(t["cy"])), 4, color, -1)
                    cv2.line(frame, (int(cx0), int(cy0)),
                             (int(t["cx"]), int(t["cy"])), color, 1)

            # fps overlay
            now = time.time()
            dt = now - self._last_t
            self._last_t = now
            if dt > 0:
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)
            cv2.putText(frame, f"{self._fps:4.1f} fps", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

            self.face_data.emit(len(visible), has_target, x_dist, y_dist)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

        cap.release()

    def stop(self):
        self._running = False
        self.wait(2000)


# ============================================================================
#  Serial reader thread (one reader; writes happen on the GUI thread)
# ============================================================================
class SerialReaderThread(QThread):
    line_received = pyqtSignal(str)

    def __init__(self, ser):
        super().__init__()
        self.ser = ser
        self._running = True

    def run(self):
        buf = b""
        while self._running:
            try:
                n = self.ser.in_waiting
                chunk = self.ser.read(n if n else 1)
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    text = line.decode(errors="replace").strip()
                    if text:
                        self.line_received.emit(text)
            except Exception as e:
                self.line_received.emit(f"[reader stopped] {e}")
                break

    def stop(self):
        self._running = False
        self.wait(1000)


# ============================================================================
#  Clickable video label (for manual target picking)
# ============================================================================
class VideoLabel(QLabel):
    clicked = pyqtSignal(int, int)   # click position in label-local pixels

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.clicked.emit(ev.x(), ev.y())


# ============================================================================
#  Push-to-talk mic recorder
# ============================================================================
class MicRecorder:
    """Records mono int16 audio while held; returns the buffer on stop."""

    def __init__(self, samplerate=MIC_SR):
        self.sr = samplerate
        self._frames = []
        self._stream = None

    def start(self):
        self._frames = []
        self._stream = sd.InputStream(samplerate=self.sr, channels=1,
                                      dtype="int16", callback=self._cb)
        self._stream.start()

    def _cb(self, indata, frames, time_info, status):
        self._frames.append(indata.copy())

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._frames:
            return None
        return np.concatenate(self._frames, axis=0).flatten()


# ============================================================================
#  Voice pipeline: speech-to-text -> ChatGPT -> text-to-speech (+ mouth sync)
# ============================================================================
class VoicePipeline(QThread):
    status = pyqtSignal(str)
    transcript = pyqtSignal(str)        # recognized user speech
    reply = pyqtSignal(str)             # assistant text
    turn_done = pyqtSignal(str, str)    # (user_text, reply_text) -> history
    mouth = pyqtSignal(bool)            # True=open while speaking
    error = pyqtSignal(str)

    def __init__(self, client, audio_int16, sr, history,
                 chat_model, voice, system_prompt):
        super().__init__()
        self.client = client
        self.audio = audio_int16
        self.sr = sr
        self.history = history
        self.chat_model = chat_model
        self.voice = voice
        self.system_prompt = system_prompt
        self._running = True

    def stop(self):
        self._running = False
        try:
            sd.stop()
        except Exception:
            pass

    def run(self):
        try:
            user_text = self._transcribe()
            if not self._running:
                return
            if not user_text:
                self.status.emit("no speech detected")
                return
            self.transcript.emit(user_text)

            self.status.emit("thinking...")
            reply_text = self._chat(user_text)
            if not self._running:
                return
            self.reply.emit(reply_text)
            self.turn_done.emit(user_text, reply_text)

            self.status.emit("speaking...")
            self._speak(reply_text)
            self.status.emit("idle")
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.mouth.emit(False)

    def _transcribe(self):
        self.status.emit("transcribing...")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(self.audio.tobytes())
        tr = self.client.audio.transcriptions.create(
            model=STT_MODEL, file=("speech.wav", buf.getvalue()))
        return (getattr(tr, "text", "") or "").strip()

    def _chat(self, user_text):
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += self.history
        messages.append({"role": "user", "content": user_text})
        resp = self.client.chat.completions.create(
            model=self.chat_model, messages=messages)
        return (resp.choices[0].message.content or "").strip()

    def _speak(self, text):
        speech = self.client.audio.speech.create(
            model=TTS_MODEL, voice=self.voice, input=text, response_format="wav")
        try:
            audio_bytes = speech.read()
        except Exception:
            audio_bytes = speech.content

        def _speak(self, text):
            speech = self.client.audio.speech.create(
                model=TTS_MODEL, voice=self.voice, input=text,
                instructions=TTS_INSTRUCTIONS, response_format="wav")
            try:
                audio_bytes = speech.read()
            except Exception:
                audio_bytes = speech.content

            # --- TEMP diagnostic: save exactly what the API sent, untouched
        with open("/tmp/dave_tts_raw.wav", "wb") as f:
            f.write(audio_bytes)
        # w0 = wave.open(io.BytesIO(audio_bytes), "rb")
        # print(f"[tts] {len(audio_bytes)} bytes  sr={w0.getframerate()} "
        #     f"ch={w0.getnchannels()} width={w0.getsampwidth()} "
        #     f"frames={w0.getnframes()}")
        #


        w = wave.open(io.BytesIO(audio_bytes), "rb")
        sr2 = w.getframerate()
        nch = w.getnchannels()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if nch > 1:
            samples = samples.reshape(-1, nch).mean(axis=1).astype(np.int16)
        self._play_with_mouth(samples, sr2)

    def _play_with_mouth(self, samples, sr):
        """Play the reply and flap the mouth from the audio envelope.

        Uses a blocking OutputStream: stream.write() blocks until the device
        consumes each block, so timing is driven by the audio clock (no wall-
        clock drift, no tail clip) and lip-sync is computed from the exact block
        being played. A 40 ms blocksize + high latency gives the buffer enough
        headroom to ride out scheduling jitter from the video thread.
        """
        if samples.size == 0:
            return
        peak = max(1.0, float(np.abs(samples).max()))
        block = max(1, int(sr * 0.04))  # 40 ms blocks
        last = None
        try:
            stream = sd.OutputStream(samplerate=sr, channels=1, dtype="int16",
                                     blocksize=block, latency="high")
            stream.start()
        except Exception as e:
            self.error.emit(f"playback: {e}")
            return
        try:
            for i in range(0, len(samples), block):
                if not self._running:
                    break
                seg = samples[i:i + block]
                segf = seg.astype(np.float32)
                level = float(np.sqrt(np.mean(segf * segf))) / peak
                open_mouth = level > MOUTH_THRESHOLD
                if open_mouth != last:
                    self.mouth.emit(bool(open_mouth))
                    last = open_mouth
                stream.write(seg)  # blocks until this block is consumed
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
            self.mouth.emit(False)

# ============================================================================
#  Main window
# ============================================================================
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Servo Head Face Tracker")
        self.resize(1180, 760)

        self.ser = None
        self.reader = None
        self.video = None
        self._last_send = 0.0
        self._disp = None        # (scaled_w, scaled_h, frame_w, frame_h)
        self.system_active = False   # mirrors the firmware's systemActive flag
        # neck control
        self.neck_angle = float(NECK_CENTER)
        self._last_neck_send = 0.0
        self._last_neck_sent = None
        # voice assistant
        self.voice_history = []
        self.recorder = MicRecorder(MIC_SR) if HAVE_SD else None
        self._client = None
        self.voice_pipeline = None
        self._mouth_state = None

        self._build_ui()
        self.refresh_ports()
        self.scan_cameras()
        self.set_connected_state(False)

    # ---------------------------------------------------------------- UI ----
    def _build_ui(self):
        # video panel
        self.video_label = VideoLabel("Camera off")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setStyleSheet(
            "background:#111; color:#666; border:1px solid #333;")
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.clicked.connect(self.on_video_click)

        # --- connection group ---
        conn = QGroupBox("Connection")
        self.port_combo = QComboBox()
        self.refresh_btn = QPushButton("\u21bb")
        self.refresh_btn.setFixedWidth(34)
        self.refresh_btn.clicked.connect(self.refresh_ports)
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self.toggle_connection)

        self.cam_combo = QComboBox()
        self.cam_scan_btn = QPushButton("\u21bb")
        self.cam_scan_btn.setFixedWidth(34)
        self.cam_scan_btn.clicked.connect(self.scan_cameras)
        self.cam_start_btn = QPushButton("Start Camera")
        self.cam_start_btn.clicked.connect(self.toggle_camera)

        cl = QGridLayout(conn)
        cl.addWidget(QLabel("Port"), 0, 0)
        cl.addWidget(self.port_combo, 0, 1)
        cl.addWidget(self.refresh_btn, 0, 2)
        cl.addWidget(self.connect_btn, 1, 0, 1, 3)
        cl.addWidget(QLabel("Camera"), 2, 0)
        cl.addWidget(self.cam_combo, 2, 1)
        cl.addWidget(self.cam_scan_btn, 2, 2)
        cl.addWidget(self.cam_start_btn, 3, 0, 1, 3)

        # --- status group ---
        ctrl = QGroupBox("Status")
        self.sys_label = QLabel("system: OFF")
        self.sys_label.setStyleSheet("color:#a33;")
        self.servo_label = QLabel("servo  X: ---   Y: ---")
        self.servo_label.setFont(QFont("Monospace", 10))
        self.neck_label = QLabel(f"neck   {NECK_CENTER:>3}\u00b0")
        self.neck_label.setFont(QFont("Monospace", 10))
        gl = QGridLayout(ctrl)
        gl.addWidget(self.sys_label, 0, 0)
        gl.addWidget(self.servo_label, 1, 0)
        gl.addWidget(self.neck_label, 2, 0)

        # --- tracking group ---
        track = QGroupBox("Tracking")
        self.track_btn = QPushButton("FACE TRACKING: OFF")
        self.track_btn.setCheckable(True)
        self.track_btn.setMinimumHeight(40)
        self.track_btn.toggled.connect(self.on_track_toggled)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Auto", "Manual"])
        self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)

        self.strategy_combo = QComboBox()
        self.strategy_combo.addItem("Largest (closest)", "largest")
        self.strategy_combo.addItem("Closest to center", "center")
        self.strategy_combo.addItem("Lock-on (sticky)", "lock")
        self.strategy_combo.currentIndexChanged.connect(self.apply_video_settings)

        self.manual_hint = QLabel("Click a numbered face to track it")
        self.manual_hint.setStyleSheet("color:#cc5;")
        self.manual_hint.setVisible(False)

        self.mirror_chk = QCheckBox("Mirror view")
        self.mirror_chk.setChecked(True)
        self.invx_chk = QCheckBox("Invert X")
        self.invy_chk = QCheckBox("Invert Y")
        for c in (self.mirror_chk, self.invx_chk, self.invy_chk):
            c.stateChanged.connect(self.apply_video_settings)
        self.coord_label = QLabel("x: ---   y: ---")
        self.coord_label.setFont(QFont("Monospace", 11))
        self.face_label = QLabel("\u25cf no face")
        self.face_label.setStyleSheet("color:#a33;")

        tl = QVBoxLayout(track)
        tl.addWidget(self.track_btn)
        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("Mode"))
        mrow.addWidget(self.mode_combo, 1)
        tl.addLayout(mrow)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Pick"))
        srow.addWidget(self.strategy_combo, 1)
        tl.addLayout(srow)
        tl.addWidget(self.manual_hint)
        tl.addWidget(self.mirror_chk)
        row = QHBoxLayout()
        row.addWidget(self.invx_chk)
        row.addWidget(self.invy_chk)
        tl.addLayout(row)
        tl.addWidget(self.face_label)
        tl.addWidget(self.coord_label)

        # --- console (log + raw command entry) ---
        logbox = QGroupBox("Serial Console")
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Monospace", 9))
        self.cmd_input = QLineEdit()
        self.cmd_input.setPlaceholderText("send any command, e.g. SYSTEM_ON or 120,-30")
        self.cmd_input.returnPressed.connect(self.send_raw_command)
        self.cmd_send_btn = QPushButton("Send")
        self.cmd_send_btn.clicked.connect(self.send_raw_command)
        crow = QHBoxLayout()
        crow.addWidget(self.cmd_input, 1)
        crow.addWidget(self.cmd_send_btn)
        ll = QVBoxLayout(logbox)
        ll.addWidget(self.log)
        ll.addLayout(crow)

        # --- voice assistant group ---
        voice = QGroupBox("Voice Assistant (ChatGPT)")
        self.talk_btn = QPushButton("\U0001F3A4  Hold to Talk")
        self.talk_btn.setMinimumHeight(46)
        self.talk_btn.pressed.connect(self.on_record_pressed)
        self.talk_btn.released.connect(self.on_record_released)
        self.voice_status = QLabel("idle")
        self.voice_status.setStyleSheet("color:#9aa;")
        self.voice_log = QTextEdit()
        self.voice_log.setReadOnly(True)
        self.voice_log.setFont(QFont("Monospace", 9))
        self.voice_log.setMaximumHeight(120)

        vl = QVBoxLayout(voice)
        vl.addWidget(self.talk_btn)
        vl.addWidget(self.voice_status)
        vl.addWidget(self.voice_log)

        if not (HAVE_SD and HAVE_OPENAI):
            self.talk_btn.setEnabled(False)
            missing = ([] if HAVE_OPENAI else ["openai"]) + \
                      ([] if HAVE_SD else ["sounddevice"])
            self.voice_status.setText("pip install " + " ".join(missing))
        elif not os.environ.get("OPENAI_API_KEY"):
            self.voice_status.setText("set OPENAI_API_KEY env var")

        side = QVBoxLayout()
        side.addWidget(conn)
        side.addWidget(ctrl)
        side.addWidget(track)
        side.addWidget(voice)
        side.addWidget(logbox, 1)

        side_w = QWidget()
        side_w.setLayout(side)
        side_scroll = QScrollArea()
        side_scroll.setWidget(side_w)
        side_scroll.setWidgetResizable(True)
        side_scroll.setFixedWidth(350)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.setFrameShape(QScrollArea.NoFrame)

        root = QHBoxLayout(self)
        root.addWidget(self.video_label, 1)
        root.addWidget(side_scroll)

        self.setStyleSheet("""
            QWidget { background:#1e1f22; color:#ddd; font-size:13px; }
            QGroupBox { border:1px solid #3a3c40; border-radius:6px;
                        margin-top:10px; padding-top:8px; }
            QGroupBox::title { subcontrol-origin: margin; left:8px;
                               padding:0 4px; color:#9aa; }
            QPushButton { background:#2c2e33; border:1px solid #444;
                          border-radius:5px; padding:7px; }
            QPushButton:hover { background:#34373d; }
            QPushButton:disabled { color:#666; border-color:#333; }
            QComboBox, QSpinBox, QTextEdit { background:#26282c;
                          border:1px solid #444; border-radius:4px; padding:3px; }
            QScrollArea { background:transparent; }
        """)

    # -------------------------------------------------------------- ports ----
    def refresh_ports(self):
        self.port_combo.clear()
        for p in serial.tools.list_ports.comports():
            tag = f"{p.device} {p.description}".lower()
            print(PORT_EXCLUDE)
            if any(x in tag for x in PORT_EXCLUDE):
                print("exlude")
                print(tag)
                continue
            print(p.device)
            self.port_combo.addItem(f"{p.device}  ({p.description})", p.device)
        if self.port_combo.count() == 0:
            self.port_combo.addItem("no ports found", None)

    def scan_cameras(self, max_index=6):
        """Probe camera indices and list the ones that actually return a frame."""
        self.cam_combo.clear()
        found = 0
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            ok = cap.isOpened() and cap.read()[0]
            cap.release()
            if ok:
                self.cam_combo.addItem(f"Camera {i}", i)
                found += 1
        if found == 0:
            self.cam_combo.addItem("no cameras found", None)
        self.log_line(f"[cameras] found {found}")

    # --------------------------------------------------------- connection ----
    def toggle_connection(self):
        if self.ser and self.ser.is_open:
            self.disconnect_serial()
        else:
            self.connect_serial()

    def connect_serial(self):
        dev = self.port_combo.currentData()
        if not dev:
            self.log_line("[error] no port selected")
            return
        try:
            self.ser = serial.Serial(dev, BAUD, timeout=0.1)
            time.sleep(0.3)  # let the R4 settle after the port-open reset
            self.reader = SerialReaderThread(self.ser)
            self.reader.line_received.connect(self.on_serial_line)
            self.reader.start()
            self.set_connected_state(True)
            self.log_line(f"[connected] {dev} @ {BAUD}")
        except Exception as e:
            self.log_line(f"[error] {e}")
            self.ser = None

    def disconnect_serial(self):
        try:
            if self.ser and self.ser.is_open:
                self.send("SYSTEM_OFF")
                time.sleep(0.05)
        except Exception:
            pass
        if self.reader:
            self.reader.stop()
            self.reader = None
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
        self.set_connected_state(False)
        self.set_system_indicator(False)
        self.log_line("[disconnected]")

    def set_connected_state(self, connected):
        self.connect_btn.setText("Disconnect" if connected else "Connect")
        self.port_combo.setEnabled(not connected)
        self.refresh_btn.setEnabled(not connected)

    # ------------------------------------------------------------- camera ----
    def toggle_camera(self):
        if self.video and self.video.isRunning():
            self.video.stop()
            self.video = None
            self.cam_start_btn.setText("Start Camera")
            self.video_label.setText("Camera off")
            self.video_label.setPixmap(QPixmap())
            self.cam_combo.setEnabled(True)
            self.cam_scan_btn.setEnabled(True)
        else:
            idx = self.cam_combo.currentData()
            if idx is None:
                self.log_line("[error] no camera selected")
                return
            self.video = VideoThread(idx)
            self.apply_video_settings()
            self.video.tracking_active = self.track_btn.isChecked()
            self.video.frame_ready.connect(self.update_frame)
            self.video.face_data.connect(self.on_face_data)
            self.video.error.connect(self.log_line)
            self.video.start()
            self.cam_start_btn.setText("Stop Camera")
            self.cam_combo.setEnabled(False)
            self.cam_scan_btn.setEnabled(False)

    def apply_video_settings(self):
        if self.video:
            self.video.mirror = self.mirror_chk.isChecked()
            self.video.invert_x = self.invx_chk.isChecked()
            self.video.invert_y = self.invy_chk.isChecked()
            self.video.mode = self._current_mode()
            self.video.auto_strategy = self.strategy_combo.currentData()

    def _current_mode(self):
        return "manual" if self.mode_combo.currentText() == "Manual" else "auto"

    def on_mode_changed(self):
        manual = self._current_mode() == "manual"
        self.strategy_combo.setEnabled(not manual)
        self.manual_hint.setVisible(manual)
        if self.video:
            self.video.mode = "manual" if manual else "auto"
            self.video.clear_target()   # force a fresh pick on every mode switch

    def on_video_click(self, x, y):
        if not (self.video and self.video.isRunning()):
            return
        if self._current_mode() != "manual" or not self.track_btn.isChecked():
            return
        if not self._disp:
            return
        sw, sh, fw, fh = self._disp
        lw, lh = self.video_label.width(), self.video_label.height()
        ox, oy = (lw - sw) / 2.0, (lh - sh) / 2.0   # letterbox offsets
        if not (ox <= x <= ox + sw and oy <= y <= oy + sh):
            return
        frx = (x - ox) / sw * fw
        fry = (y - oy) / sh * fh
        self.video.set_manual_click(frx, fry)

    def update_frame(self, qimg):
        scaled = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._disp = (scaled.width(), scaled.height(), qimg.width(), qimg.height())
        self.video_label.setPixmap(scaled)

    # ----------------------------------------------------------- tracking ----
    def on_face_data(self, num_faces, has_target, x_dist, y_dist):
        if has_target:
            self.face_label.setText(f"\u25cf tracking  ({num_faces} face"
                                    f"{'s' if num_faces != 1 else ''})")
            self.face_label.setStyleSheet("color:#5c5;")
            self.coord_label.setText(f"x: {x_dist:7.1f}   y: {y_dist:7.1f}")
        elif num_faces > 0:
            msg = "click a face" if self._current_mode() == "manual" else "acquiring"
            self.face_label.setText(f"\u25cf {msg}  ({num_faces})")
            self.face_label.setStyleSheet("color:#cc5;")
            self.coord_label.setText("x: ---   y: ---")
        else:
            self.face_label.setText("\u25cf no face")
            self.face_label.setStyleSheet("color:#a33;")
            self.coord_label.setText("x: ---   y: ---")

        if not (has_target and self.track_btn.isChecked() and self.system_active
                and self.ser and self.ser.is_open):
            return
        now = time.time()
        if now - self._last_send < SEND_INTERVAL_S:
            return
        self._last_send = now
        # self.send(f"{int(x_dist): d}, {int(y_dist): d}", echo=False)
        self.send(f"{x_dist:.1f} , {y_dist:.1f}", echo=False)



        self._update_neck(x_dist)

    def _update_neck(self, x_dist):
        """Drive the neck servo to keep the face horizontally centered.

        Closed loop via the camera: as the neck turns toward the face, the face
        re-centers, the offset shrinks below the deadband, and the neck settles.
        """
        if not (self.system_active and self.ser and self.ser.is_open):
            return
        now = time.time()
        if now - self._last_neck_send < NECK_SEND_INTERVAL:
            return
        nx = max(-1.0, min(1.0, x_dist / X_HALF))
        if abs(nx) > NECK_DEADBAND:
            step = NECK_GAIN * nx
            if NECK_INVERT:
                step = -step
            self.neck_angle = max(NECK_MIN, min(NECK_MAX, self.neck_angle + step))
        angle = int(round(self.neck_angle))
        if angle != self._last_neck_sent:
            self._last_neck_send = now
            self._last_neck_sent = angle
            self.send(f"NECK,{angle}", echo=False)
            self.neck_label.setText(f"neck   {angle:>3}\u00b0")

    def _recenter_neck(self):
        self.neck_angle = float(NECK_CENTER)
        self._last_neck_sent = None
        self.neck_label.setText(f"neck   {NECK_CENTER:>3}\u00b0")
        if self.ser and self.ser.is_open:
            self.send(f"NECK,{NECK_CENTER}", echo=False)

    # ------------------------------------------------------------- system ----
    def on_track_toggled(self, on):
        # the tracking toggle is now the system on/off control
        self.track_btn.setText("FACE TRACKING: ON" if on else "FACE TRACKING: OFF")
        self.track_btn.setStyleSheet(
            "background:#2c6e2c; border:1px solid #4a4;" if on else "")
        self.send("SYSTEM_ON" if on else "SYSTEM_OFF")
        self.set_system_indicator(on)
        if not on:
            self._recenter_neck()
        if self.video:
            self.video.tracking_active = on
            if on and self._current_mode() == "manual":
                self.video.clear_target()

    def set_system_indicator(self, active):
        self.system_active = active
        self.sys_label.setText(f"system: {'ON' if active else 'OFF'}")
        self.sys_label.setStyleSheet("color:#5c5;" if active else "color:#a33;")

    # ----------------------------------------------------------- serial io ---
    def send_raw_command(self):
        cmd = self.cmd_input.text().strip()
        if cmd:
            self.send(cmd)
            self.cmd_input.clear()

    def send(self, cmd, echo=True):
        if not (self.ser and self.ser.is_open):
            self.log_line("[error] not connected")
            return
        try:
            self.ser.write((cmd + "\n").encode())
            if echo:
                self.log_line(f">> {cmd}")
        except Exception as e:
            self.log_line(f"[write error] {e}")

    def on_serial_line(self, text):
        """Parse the firmware's output to mirror its state, then log it."""
        if text == "ACK: SYSTEM_ON":
            self.set_system_indicator(True)
        elif text == "ACK: SYSTEM_OFF":
            self.set_system_indicator(False)
        elif text.startswith("DEBUG: X="):
            m = re.search(r"X=([-\d.]+)\s+Y=([-\d.]+)", text)
            if m:
                self.servo_label.setText(
                    f"servo  X: {float(m.group(1)):6.1f}   Y: {float(m.group(2)):6.1f}")
        self.log_line(text)

    def log_line(self, text):
        self.log.append(text)
        sb = self.log.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ------------------------------------------------------- voice assistant --
    def _append_voice(self, who, text):
        self.voice_log.append(f"{who}: {text}")
        sb = self.voice_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _get_openai_client(self):
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            return None
        if self._client is None:
            self._client = OpenAI(api_key=key)
        return self._client

    def on_record_pressed(self):
        if not (HAVE_SD and HAVE_OPENAI) or not self.recorder:
            return
        if self.voice_pipeline and self.voice_pipeline.isRunning():
            return
        try:
            self.recorder.start()
            self.voice_status.setText("listening...")
            self.talk_btn.setText("\U0001F3A4  Listening - release to send")
        except Exception as e:
            self.voice_status.setText(f"mic error: {e}")

    def on_record_released(self):
        if not (HAVE_SD and HAVE_OPENAI) or not self.recorder:
            return
        self.talk_btn.setText("\U0001F3A4  Hold to Talk")
        try:
            audio = self.recorder.stop()
        except Exception as e:
            self.voice_status.setText(f"mic error: {e}")
            return
        if audio is None or len(audio) < int(0.3 * MIC_SR):
            self.voice_status.setText("too short")
            return
        client = self._get_openai_client()
        if client is None:
            self.voice_status.setText("set OPENAI_API_KEY env var")
            return

        self.talk_btn.setEnabled(False)
        self.voice_pipeline = VoicePipeline(
            client, audio, MIC_SR, list(self.voice_history),
            CHAT_MODEL, TTS_VOICE, VOICE_SYSTEM_PROMPT)
        self.voice_pipeline.status.connect(self.voice_status.setText)
        self.voice_pipeline.transcript.connect(lambda t: self._append_voice("You", t))
        self.voice_pipeline.reply.connect(lambda t: self._append_voice("DAVE", t))
        self.voice_pipeline.turn_done.connect(self.on_turn_done)
        self.voice_pipeline.mouth.connect(self.on_mouth)
        self.voice_pipeline.error.connect(
            lambda e: self.voice_status.setText(f"error: {e}"))
        self.voice_pipeline.finished.connect(
            lambda: self.talk_btn.setEnabled(True))
        self.voice_pipeline.start()

    def on_turn_done(self, user_text, reply_text):
        self.voice_history.append({"role": "user", "content": user_text})
        self.voice_history.append({"role": "assistant", "content": reply_text})
        self.voice_history = self.voice_history[-VOICE_HISTORY_MAX:]

    def on_mouth(self, open_mouth):
        if open_mouth == self._mouth_state:
            return
        self._mouth_state = open_mouth
        if self.ser and self.ser.is_open:
            self.send("MOUTH_OPEN" if open_mouth else "MOUTH_CLOSE", echo=False)

    # ------------------------------------------------------------- cleanup ---
    def closeEvent(self, event):
        if self.voice_pipeline and self.voice_pipeline.isRunning():
            self.voice_pipeline.stop()
            self.voice_pipeline.wait(1500)
        if self.video:
            self.video.stop()
        self.disconnect_serial()
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()