"""
Road & Phone Detection using YOLOv8
Detects: person, car, and cell phone.

Usage:
    python detect_road.py --source input.jpg
    python detect_road.py --source input.mp4
    python detect_road.py --source 0

The annotated result is saved in the runs/detect/predict folder.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Detect people, cars, and cell phones in an image or video."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an image/video file, or 0 to use a webcam.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model weights (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence (default: 0.25).",
    )
    args = parser.parse_args()

    # COCO class IDs: person=0, car=2, cell phone=67
    target_classes = [0, 2, 67]

    model = YOLO(args.model)

    results = model.predict(
        source=args.source,
        classes=target_classes,
        conf=args.confidence,
        save=True,
        show=False,
    )

    print("Detection completed.")
    print("Detected objects:")
    found = set()

    for result in results:
        if result.boxes is None:
            continue
        for class_id in result.boxes.cls.tolist():
            found.add(model.names[int(class_id)])

    if found:
        for name in sorted(found):
            print(f"- {name}")
    else:
        print("- No target objects detected.")

    print("Annotated output is saved in the runs/detect/predict folder.")


if __name__ == "__main__":
    main()
