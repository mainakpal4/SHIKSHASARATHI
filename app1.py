import os
import cv2
import json
import time
import pickle
import threading
import mediapipe as mp
import numpy as np
from flask import Flask, send_from_directory, render_template, Response, jsonify, request, stream_with_context
# from flask_cors import CORS
app = Flask(__name__)
# CORS(app)

# -------------------------------
# Load model + mappings
# -------------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(base_dir, "sign_language_model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(base_dir, "letter_mapping.pkl"), "rb") as f:
    letter_mapping = pickle.load(f)

# -------------------------------
# MediaPipe setup
# -------------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# -------------------------------
# Camera + prediction state
# -------------------------------
cap = None                   # OpenCV VideoCapture
running = False              # camera loop flag
lock = threading.Lock()      # protect shared state

# State exposed to SSE /stream
state = {
    "current_letter": "",
    "word": "",
    "sentence": ""
}

# Debounce to avoid spamming repeated same letters
_prev_letter = ""
_same_count = 0
STABLE_FRAMES = 6  # add a letter after it's stable for N frames


def _reset_text_state():
    global state, _prev_letter, _same_count
    with lock:
        state["current_letter"] = ""
        state["word"] = ""
        state["sentence"] = ""
    _prev_letter = ""
    _same_count = 0


def _append_letter(letter: str):
    """Very simple text builder. Extend to handle 'space', 'del', etc."""
    global state
    if not letter:
        return
    with lock:
        # Customize special tokens if your model outputs them
        L = letter.strip()

        if L.lower() in ["space", "_", "<space>"]:
            state["word"] += " " if not state["word"].endswith(" ") else ""
            return

        if L.lower() in ["del", "delete", "<del>"]:
            state["word"] = state["word"][:-1]
            return

        # Append alphabetical letters
        if len(L) == 1 and L.isalpha():
            state["word"] += L

        # If word ends with '.', finalize a sentence (simple heuristic)
        if state["word"].endswith("."):
            state["sentence"] = (state["sentence"] + " " + state["word"]).strip()
            state["word"] = ""


def _predict_from_landmarks(lms_flat):
    """
    Runs model.predict on a single flattened landmark vector.
    Handles whether model returns index or label.
    """
    pred = model.predict([lms_flat])[0]  # sklearn-style predict
    # If pred is an index -> map to letter; if already a letter, pass through
    if pred in letter_mapping:
        return str(letter_mapping[pred])
    return str(pred)


def gen_frames():
    """
    MJPEG generator for /video_feed.
    Also updates the global text state + debouncing.
    """
    global cap, running, _prev_letter, _same_count

    while running and cap and cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        predicted_letter = ""

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # Draw landmarks for visualization
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract and normalize landmarks
            xs = [lm.x for lm in hand_landmarks.landmark]
            ys = [lm.y for lm in hand_landmarks.landmark]
            min_x, min_y = min(xs), min(ys)

            lms_flat = []
            for lm in hand_landmarks.landmark:
                lms_flat.extend([lm.x - min_x, lm.y - min_y])

            # Predict
            predicted_letter = _predict_from_landmarks(lms_flat)

            # Debounce logic (only append when stable for STABLE_FRAMES)
            if predicted_letter == _prev_letter:
                _same_count += 1
            else:
                _prev_letter = predicted_letter
                _same_count = 1

            with lock:
                state["current_letter"] = predicted_letter

            if _same_count >= STABLE_FRAMES:
                _append_letter(predicted_letter)
                _same_count = 0  # reset so it won't append every frame

        # Overlay current letter
        with lock:
            overlay = f"Letter: {state['current_letter']}"
        cv2.putText(frame, overlay, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2)

        # Encode JPEG and yield
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


# -------------------------------
# Routes
# -------------------------------

@app.route("/")
def root():
    # Redirect convenience to /sign if you like; or serve a simple info page.
    return send_from_directory(base_dir, "sign.html")


@app.route("/sign")
def serve_sign():
    # If sign.html is in the SAME folder as app.py
    return send_from_directory(base_dir, "sign.html")


@app.route("/start", methods=["POST", "GET"])
def start_camera():
    global cap, running
    if not running:
        cap = cv2.VideoCapture(0)
        # Optional: set resolution / FPS if you want
        # cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # cap.set(cv2.CAP_PROP_FPS, 30)
        running = True
        _reset_text_state()
        return jsonify({"ok": True, "msg": "Camera started"})
    return jsonify({"ok": True, "msg": "Camera already running"})


@app.route("/stop", methods=["POST", "GET"])
def stop_camera():
    global cap, running
    running = False
    if cap:
        try:
            cap.release()
        except Exception:
            pass
        cap = None
    return jsonify({"ok": True, "msg": "Camera stopped"})


@app.route("/video_feed")
def video_feed():
    # If the camera isn't started yet, start it automatically (optional)
    global running
    if not running:
        # Autostart to make <img src="/video_feed"> work even without /start
        start_camera()
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stream")
def stream():
    """
    Server-Sent Events endpoint that pushes JSON with
    current_letter, word, sentence ~10 times/sec.
    """
    @stream_with_context
    def event_gen():
        while True:
            with lock:
                payload = json.dumps(state)
            yield f"data: {payload}\n\n"
            time.sleep(0.1)

    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",  # for some proxies/servers
    }
    return Response(event_gen(), headers=headers)


@app.route("/clear", methods=["POST"])
def clear_state():
    _reset_text_state()
    return jsonify({"ok": True})


@app.route("/chat", methods=["POST"])
def chat():
    """
    Simple placeholder. Replace with your real LLM/bot.
    """
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()
    if not user_msg:
        return jsonify({"reply": "Hi! Ask me anything about the prediction or app."})
    # Tiny rule-based reply
    if "hello" in user_msg.lower():
        return jsonify({"reply": "Hello! How can I help you today?"})
    return jsonify({"reply": f"You said: {user_msg}"})


if __name__ == "__main__":
    # Important in debug: threaded True so MJPEG + SSE can coexist
    app.run(host="0.0.0.0", port=5001, debug=True, threaded=True)