from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
import time

model = YOLO("yolov8n.pt")

tracker = DeepSort(
    max_age=30,
    n_init=3,
    max_cosine_distance=0.4
)

video_path = "videos/input.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Video source not found")

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

output_path = "outputs/output.mp4"

writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (frame_width, frame_height)
)

prev_time = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)[0]

    detections = []

    for detection in results.boxes.data.tolist():
        x1, y1, x2, y2, confidence, class_id = detection

        if confidence < 0.5:
            continue

        detections.append(
            (
                [x1, y1, x2 - x1, y2 - y1],
                confidence,
                int(class_id)
            )
        )

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id

        left, top, right, bottom = map(int, track.to_ltrb())

        class_id = track.get_det_class()

        class_name = model.names[class_id]

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{class_name} #{track_id}",
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    current_time = time.time()

    fps_display = 1 / (current_time - prev_time) if prev_time else 0

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps_display)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    writer.write(frame)

    cv2.imshow("Object Detection and Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
writer.release()
cv2.destroyAllWindows()