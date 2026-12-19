import csv
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

EYE_MODEL_PATH = "models/eye_mobilenet.keras"
LSTM_MODEL_PATH = "models/drowsiness_lstm.keras"
LOG_PATH = "outputs/alerts.csv"
ROAD_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


def load_keras_model_safe(path):
    if not os.path.exists(path):
        return None
    try:
        import tensorflow as tf

        return tf.keras.models.load_model(path)
    except Exception as exc:
        print(f"[WARN] Could not load {path} (using fallback): {exc}")
        return None


def load_cascade_safe(filename):
    try:
        if not hasattr(cv2, "data") or not hasattr(cv2, "CascadeClassifier"):
            return None
        cascade_path = os.path.join(cv2.data.haarcascades, filename)
        cascade = cv2.CascadeClassifier(cascade_path)
        return None if cascade.empty() else cascade
    except Exception:
        return None


def resolve_yolo_weights():
    if os.path.exists("models/yolov8n.pt"):
        return "models/yolov8n.pt"
    return "yolov8n.pt"


eye_model = load_keras_model_safe(EYE_MODEL_PATH)
lstm_model = load_keras_model_safe(LSTM_MODEL_PATH)
yolo_model = YOLO(resolve_yolo_weights())

face_cascade = load_cascade_safe("haarcascade_frontalface_default.xml")
eye_cascade = load_cascade_safe("haarcascade_eye.xml")

eye_history = []


def predict_eye_prob(frame):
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
                resized = cv2.resize(eye_crop, (224, 224))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                pred = float(eye_model.predict(np.expand_dims(rgb, 0), verbose=0)[0][0])
                return max(0.0, min(1.0, pred))
            except Exception:
                return 0.15
        return 0.15

    return 0.65 if eye_model is None else 0.55


def update_drowsy_score(eye_prob):
    eye_history.append(eye_prob)
    if len(eye_history) > 20:
        eye_history.pop(0)

    if lstm_model is not None and len(eye_history) == 20:
        try:
            seq = np.array(eye_history, dtype=np.float32).reshape(1, 20, 1)
            score = float(lstm_model.predict(seq, verbose=0)[0][0])
            score = max(0.0, min(1.0, score))
            return score, score >= 0.6
        except Exception:
            pass

    score = float(np.mean(eye_history))
    return score, score >= 0.6


def run_monitor(source=0):
    os.makedirs("outputs", exist_ok=True)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Camera/video open nahi hua. MP4 path pass karke try karo.")
        return

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["timestamp", "eye_prob", "drowsy_score", "phone_alert", "road_count"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = yolo_model(frame, verbose=False)[0]
            phone_alert = False
            road_count = 0

            if results.boxes is not None:
                for box in results.boxes:
                    label = yolo_model.names[int(box.cls[0])]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    if label == "cell phone":
                        phone_alert = True
                    if label in ROAD_CLASSES:
                        road_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )

            eye_prob = predict_eye_prob(frame)
            drowsy_score, drowsy_alert = update_drowsy_score(eye_prob)

            status = []
            if drowsy_alert:
                status.append("DROWSY ALERT")
            if phone_alert:
                status.append("PHONE DETECTED")
            banner = " | ".join(status) if status else "SAFE"
            color = (0, 0, 255) if status else (0, 200, 0)

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), color, -1)
            cv2.putText(
                frame,
                f"{banner} | Score: {drowsy_score:.2f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            if status:
                writer.writerow(
                    [
                        round(time.time(), 2),
                        round(eye_prob, 3),
                        round(drowsy_score, 3),
                        phone_alert,
                        road_count,
                    ]
                )

            cv2.imshow("Driver Safety Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_monitor(0)