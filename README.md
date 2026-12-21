Automated Driver Safety and Alert Monitor
Algorithms: YOLO, MobileNetV2 (transfer learning), LSTM
Run: python src/monitor.py
## Component Status
- **Eye Detection (MobileNetV2):** Ready (`models/eye_mobilenet.keras`, `0` = Closed, `1` = Open)
- **Road & Phone Detection (YOLOv8):** Ready (`src/detect_road.py`, pretrained COCO `yolov8n.pt`, soft phone warning)
- **LSTM Drowsiness Timer:** Pending verified training (draft archive in `models/drowsiness_lstm.keras.zip`; temporary 20-frame rule-based fallback active in `src/monitor.py`)
