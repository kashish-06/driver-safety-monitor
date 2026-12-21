import argparse
from collections import deque
import csv
import os
from pathlib import Path
import threading
import time
import cv2
import numpy as np
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None

ROOT = Path(__file__).resolve().parent.parent
EYE_MODEL_PATH = ROOT / "models" / "eye_mobilenet.keras"
LSTM_MODEL_PATH = ROOT / "models" / "drowsiness_lstm.keras"
LSTM_DRAFT_ZIP_PATH = ROOT / "models" / "drowsiness_lstm.keras.zip"
LOG_PATH = ROOT / "outputs" / "alerts.csv"

ROAD_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
TARGET_COCO_CLASSES = [0, 2, 67]  # person, car, cell phone
DROWSY_THRESHOLD = 0.5

# Sound alert cooldowns (seconds)
DROWSY_SOUND_COOLDOWN = 2.0
PHONE_SOUND_COOLDOWN = 3.0

_sound_lock = threading.Lock()
_last_sound_time = {"drowsy": 0.0, "phone": 0.0}
_audio_disabled_logged = False


def load_keras_model_safe(path: Path, is_optional_draft: bool = False):
    if not path.exists():
        return None
    try:
        from tensorflow.keras.models import load_model

        return load_model(path)
    except Exception as exc:
        if not is_optional_draft:
            print(f"[WARN] Could not load {path} (using fallback): {exc}")
        return None


def load_cascade_safe(filename: str):
    try:
        if not hasattr(cv2, "data") or not hasattr(cv2, "CascadeClassifier"):
            return None
        cascade_path = os.path.join(cv2.data.haarcascades, filename)
        cascade = cv2.CascadeClassifier(cascade_path)
        return None if cascade.empty() else cascade
    except Exception:
        return None


def resolve_yolo_weights() -> str:
    local_weights = ROOT / "models" / "yolov8n.pt"
    if local_weights.exists():
        return str(local_weights)
    return "yolov8n.pt"


def load_member_c_detector():
    try:
        from .detect_road import detect_objects

        return detect_objects
    except Exception:
        try:
            from detect_road import detect_objects

            return detect_objects
        except Exception:
            return None


def preprocess_mobilenet_v2(eye_bgr: np.ndarray) -> np.ndarray:
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    resized = cv2.resize(eye_bgr, (224, 224))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    return preprocess_input(np.expand_dims(rgb, axis=0))


def play_alert_sound(alert_type: str, enabled: bool = True):
    """Non-blocking alert tone so webcam FPS does not drop."""
    global _audio_disabled_logged
    if not enabled or winsound is None:
        return

    cooldown = DROWSY_SOUND_COOLDOWN if alert_type == "drowsy" else PHONE_SOUND_COOLDOWN
    now = time.monotonic()

    with _sound_lock:
        last_t = _last_sound_time.get(alert_type, 0.0)
        if now - last_t < cooldown:
            return
        _last_sound_time[alert_type] = now

    def _beep():
        global _audio_disabled_logged
        try:
            if alert_type == "drowsy":
                winsound.Beep(1450, 320)
                time.sleep(0.08)
                winsound.Beep(1450, 320)
            else:
                winsound.Beep(950, 240)
        except Exception as exc:
            if not _audio_disabled_logged:
                print(f"[WARN] Sound alert skipped: {exc}")
                _audio_disabled_logged = True

    threading.Thread(target=_beep, daemon=True).start()


eye_model = load_keras_model_safe(EYE_MODEL_PATH)
lstm_model = load_keras_model_safe(LSTM_MODEL_PATH, is_optional_draft=True)
yolo_model = YOLO(resolve_yolo_weights())
detect_objects = load_member_c_detector()

face_cascade = load_cascade_safe("haarcascade_frontalface_default.xml")
eye_cascade = load_cascade_safe("haarcascade_eye.xml")

eye_closed_history = deque(maxlen=20)
_last_phone_log_time = 0.0


def predict_eye_closed_prob(frame: np.ndarray) -> float:
    """Returns p_closed in [0, 1] using agreed convention: p_closed = 1 - p_open."""
    if face_cascade is None:
        return 0.20

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)
    if len(faces) == 0:
        return 0.35

    x, y, w, h = faces[0]
    roi_gray = gray[y : y + int(h * 0.6), x : x + w]

    if eye_cascade is None:
        return 0.20

    eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)
    if len(eyes) > 0:
        ex, ey, ew, eh = eyes[0]
        eye_crop = frame[y + ey : y + ey + eh, x + ex : x + ex + ew]
        if eye_model is not None and eye_crop.size > 0:
            try:
                batch = preprocess_mobilenet_v2(eye_crop)
                p_open = float(eye_model.predict(batch, verbose=0)[0][0])
                p_open = max(0.0, min(1.0, p_open))
                return 1.0 - p_open
            except Exception:
                return 0.15
        return 0.15

    # Eye cascade missed inside face ROI -> treat as likely closed
    return 0.65 if eye_model is None else 0.75


def update_drowsy_score(p_closed: float) -> tuple[float, bool, str]:
    eye_closed_history.append(float(np.clip(p_closed, 0.0, 1.0)))

    if lstm_model is not None and len(eye_closed_history) == 20:
        try:
            seq = np.array(eye_closed_history, dtype=np.float32).reshape(1, 20, 1)
            score = float(lstm_model.predict(seq, verbose=0)[0][0])
            score = max(0.0, min(1.0, score))
            return score, score >= DROWSY_THRESHOLD, "LSTM"
        except Exception:
            pass

    score = float(np.mean(eye_closed_history))
    return score, score >= 0.6, "FALLBACK"


def run_yolo_on_frame(frame: np.ndarray) -> tuple[bool, int]:
    global _last_phone_log_time
    phone_detected = False
    road_count = 0

    # Try Member 3 helper if its signature accepts a frame
    if detect_objects is not None:
        try:
            helper_out = detect_objects(frame)
            if isinstance(helper_out, dict):
                labels = [str(k).lower() for k in helper_out.keys()]
                phone_detected = any("phone" in lbl for lbl in labels)
        except TypeError:
            pass
        except Exception:
            pass

    results = yolo_model.predict(
        source=frame,
        classes=TARGET_COCO_CLASSES,
        conf=0.25,
        save=False,
        show=False,
        verbose=False,
    )[0]

    if results.boxes is not None:
        for box in results.boxes:
            label = yolo_model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "cell phone":
                phone_detected = True
            if label in ROAD_CLASSES:
                road_count += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

    if phone_detected:
        now = time.time()
        if now - _last_phone_log_time >= 3.0:
            print("[SOFT WARNING] Cell phone detected in frame.")
            _last_phone_log_time = now

    return phone_detected, road_count


def run_monitor(source=0, sound_enabled: bool = True):
    if lstm_model is None and LSTM_DRAFT_ZIP_PATH.exists():
        print("[INFO] Trained LSTM not found; using 20-frame fallback (draft zip kept).")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Camera/video open nahi hua. --source path/to/video.mp4 pass karke try karo.")
        return

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(
                ["timestamp", "p_closed", "drowsy_score", "drowsy_mode", "phone_alert", "road_count"]
            )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            phone_alert, road_count = run_yolo_on_frame(frame)
            p_closed = predict_eye_closed_prob(frame)
            drowsy_score, drowsy_alert, drowsy_mode = update_drowsy_score(p_closed)

            status = []
            if drowsy_alert:
                status.append(f"DROWSY ALERT ({drowsy_mode})")
                play_alert_sound("drowsy", enabled=sound_enabled)
            if phone_alert:
                status.append("PHONE WARNING")
                if not drowsy_alert:
                    play_alert_sound("phone", enabled=sound_enabled)

            banner = " | ".join(status) if status else f"SAFE ({drowsy_mode})"
            color = (0, 0, 255) if drowsy_alert else ((0, 165, 255) if phone_alert else (0, 200, 0))

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), color, -1)
            cv2.putText(
                frame,
                f"{banner} | Score: {drowsy_score:.2f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            if status:
                writer.writerow(
                    [
                        round(time.time(), 2),
                        round(p_closed, 3),
                        round(drowsy_score, 3),
                        drowsy_mode,
                        phone_alert,
                        road_count,
                    ]
                )

            cv2.imshow("Driver Safety Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


def parse_source(raw: str):
    return int(raw) if raw.isdigit() else raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Driver Safety & Alert Monitor")
    parser.add_argument("--source", default="0", help="Webcam index (0) or video/image path.")
    parser.add_argument("--no-sound", action="store_true", help="Disable audio alarm beeps.")
    args = parser.parse_args()
    run_monitor(parse_source(args.source), sound_enabled=not args.no_sound)