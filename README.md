# Object Detection and Tracking System

Real time object detection and multi-object tracking using YOLOv8 and Deep SORT.

## Features

- Real-time object detection with YOLOv8
- Multi-object tracking with unique, persistent IDs
- Webcam and video file support
- Live FPS monitoring
- Annotated output video saving

## Tech Stack

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- Deep SORT

## Installation

```bash
git clone https://github.com/wajahat8210/Object-Detection-and-Tracking.git
cd Object-Detection-and-Tracking
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run on a video file:

```bash
python main_video.py
```

Run on a webcam:

```bash
python main_webcam.py
```

## Project Structure

```
Object-Detection-and-Tracking/
├── main_video.py
├── main_webcam.py
├── requirements.txt
├── .gitignore
└── README.md
```
