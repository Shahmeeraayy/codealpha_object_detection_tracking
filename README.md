# Task 4: Object Detection and Tracking

Standalone CodeAlpha AI internship project for detecting objects in video and assigning tracking IDs over time.

## Features

- Upload video files in MP4, MOV, AVI, or MKV format
- Detect objects with a pre-trained YOLO model
- Track objects with ByteTrack or BoT-SORT
- Draw bounding boxes, class labels, confidence, and tracking IDs
- Preserve source video FPS where available
- Show run statistics after processing
- Download the annotated output video
- Built-in demo clip option for quick evaluation
- Runtime, FPS, resolution, and per-frame object analytics
- Downloadable JSON detection report

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\streamlit run app.py
```

## Assignment Mapping

- Video input: implemented with video upload.
- Pre-trained detector: YOLO from Ultralytics.
- Frame processing: OpenCV writes annotated frames into output video.
- Tracking: ByteTrack or BoT-SORT.
- Display output: Streamlit video preview and download button.

## Demo Suggestion

Use a short 5 to 15 second video with people, vehicles, or common objects. Short clips process quickly and make the tracking IDs easy to explain.

If you do not have a video ready, select the built-in demo clip in the app and run detection with the default settings.

The built-in demo clip is selected by default so the project can be evaluated immediately after setup.
