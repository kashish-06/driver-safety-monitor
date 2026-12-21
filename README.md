# Automated Driver Safety and Alert Monitor

Real-time driver monitoring system integrating road object detection, eye-state classification, and drowsiness sequence tracking.

- **Algorithms:** YOLOv8 (`yolov8n.pt`), MobileNetV2 (transfer learning), LSTM
- **Run (webcam):** `python -m src.monitor`
- **Run (video/image):** `python -m src.monitor --source path/to/video.mp4`

## Project Structure
- `src/monitor.py` — Main monitoring and alert pipeline
- `src/detect_road.py` — Road/object detection helper module
- `models/eye_mobilenet.keras` — Eye-state model (`(None, 224, 224, 3)`)
- `models/drowsiness_lstm.keras` — Drowsiness LSTM model (`(None, 20, 1)`)
- `outputs/` — Alert logs (`alerts.csv`), training plots (`accuracy.png`, `loss.png`), and sample outputs
