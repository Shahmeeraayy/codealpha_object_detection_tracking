from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
import streamlit as st
import ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ARTIFACT_DIR / "outputs"
DEFAULT_MODEL = ROOT.parent / "yolov8n.pt"


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f8fafc; color: #111827; }
        [data-testid="stHeader"] { background: transparent; }
        .header {
            border-bottom: 1px solid #d8dee9;
            margin-bottom: 1rem;
            padding-bottom: 1rem;
        }
        .header h1 { margin: 0; font-size: 2.1rem; letter-spacing: 0; }
        .header p { margin: 0.35rem 0 0; color: #5b6472; max-width: 820px; }
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 6px;
            background: #7c2d12;
            border: 1px solid #7c2d12;
            color: white;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def save_upload(file_bytes: bytes, suffix: str) -> Path:
    ensure_dirs()
    path = ARTIFACT_DIR / f"input_{int(time.time())}{suffix}"
    path.write_bytes(file_bytes)
    return path


def get_video_metadata(input_path: Path) -> tuple[float, int, int]:
    capture = cv2.VideoCapture(str(input_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    return float(fps), width, height


def create_demo_video() -> Path:
    ensure_dirs()
    asset_path = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
    if not asset_path.exists():
        raise FileNotFoundError("Ultralytics demo asset was not found after installation.")

    frame = cv2.imread(str(asset_path))
    if frame is None:
        raise RuntimeError("Could not load Ultralytics demo image.")

    frame = cv2.resize(frame, (640, 480))
    output_path = ARTIFACT_DIR / "demo_clip.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (640, 480))
    try:
        for index in range(48):
            shift = int(18 * (index / 47))
            canvas = frame.copy()
            matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float32)
            canvas = cv2.warpAffine(canvas, matrix, (640, 480))
            writer.write(canvas)
    finally:
        writer.release()
    return output_path


def process_video(
    input_path: Path,
    model_path: str,
    confidence: float,
    iou: float,
    tracker: str,
    frame_limit: int,
) -> tuple[Path, dict[str, object]]:
    ensure_dirs()
    model = load_model(model_path)
    fps, width, height = get_video_metadata(input_path)
    output_path = OUTPUT_DIR / f"tracked_output_{int(time.time())}.mp4"
    started = time.perf_counter()

    results = model.track(
        source=str(input_path),
        conf=confidence,
        iou=iou,
        tracker=tracker,
        stream=True,
        verbose=False,
        persist=True,
    )

    writer = None
    total_frames = 0
    unique_track_ids: set[int] = set()
    max_objects = 0
    total_objects = 0
    class_counts: Counter[str] = Counter()
    frame_counts: list[int] = []
    progress = st.progress(0, text="Processing video frames...")

    try:
        for result in results:
            annotated = result.plot()
            height, width = annotated.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )

            boxes = result.boxes
            current_objects = 0
            if boxes is not None:
                current_objects = len(boxes)
                if boxes.id is not None:
                    unique_track_ids.update(int(value) for value in boxes.id.tolist())
                if boxes.cls is not None:
                    names = result.names
                    for class_id in boxes.cls.tolist():
                        class_counts[names[int(class_id)]] += 1

            total_frames += 1
            total_objects += current_objects
            max_objects = max(max_objects, current_objects)
            frame_counts.append(current_objects)
            writer.write(annotated)

            if frame_limit > 0:
                progress.progress(min(total_frames / frame_limit, 1.0), text=f"Processed {total_frames} frames")
                if total_frames >= frame_limit:
                    break
    finally:
        progress.empty()
        if writer is not None:
            writer.release()

    processing_seconds = round(time.perf_counter() - started, 2)
    summary = {
        "frames": total_frames,
        "unique_tracks": len(unique_track_ids),
        "max_objects": max_objects,
        "average_objects": round(total_objects / total_frames, 2) if total_frames else 0.0,
        "class_counts": dict(class_counts.most_common(10)),
        "frame_counts": frame_counts,
        "processing_seconds": processing_seconds,
        "source_fps": round(fps, 2),
        "source_resolution": f"{width}x{height}" if width and height else "unknown",
        "processed_fps": round(total_frames / processing_seconds, 2) if processing_seconds else 0.0,
        "model": Path(model_path).name,
        "tracker": tracker.replace(".yaml", ""),
    }
    return output_path, summary


def build_report(summary: dict[str, object]) -> str:
    return json.dumps(
        {
            "project": "CodeAlpha Task 4 - Object Detection and Tracking",
            "summary": summary,
        },
        indent=2,
    )


def main() -> None:
    st.set_page_config(page_title="CodeAlpha Task 4 - Object Tracking", layout="wide")
    apply_styles()
    ensure_dirs()

    st.markdown(
        """
        <div class="header">
            <h1>Object Detection and Tracking</h1>
            <p>Upload a video, detect objects with YOLO, track them over time, and export an annotated video with labels and IDs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    control_col, output_col = st.columns([1.0, 1.0], gap="large")

    with control_col:
        st.subheader("Video Input")
        uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "avi", "mkv"])
        use_demo = st.checkbox("Use built-in demo clip", value=True)
        model_choice = st.selectbox(
            "YOLO model",
            ["yolov8n.pt", "yolov8s.pt", "custom path"],
            help="The nano model is fastest and best for demos.",
        )
        custom_model = ""
        if model_choice == "custom path":
            custom_model = st.text_input("Custom model path")
        if custom_model:
            model_path = custom_model
        elif model_choice == "yolov8n.pt" and DEFAULT_MODEL.exists():
            model_path = str(DEFAULT_MODEL)
        else:
            model_path = model_choice

        confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.35, step=0.05)
        iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, step=0.05)
        tracker = st.selectbox("Tracker", ["bytetrack.yaml", "botsort.yaml"])
        frame_limit = st.number_input(
            "Frame limit for quick demo",
            min_value=0,
            max_value=2000,
            value=300,
            step=30,
            help="Use 0 to process the full video.",
        )
        run = st.button("Run detection and tracking", use_container_width=True)

        if run:
            if uploaded is None and not use_demo:
                st.warning("Upload a video or select the built-in demo clip.")
            else:
                if use_demo:
                    input_path = create_demo_video()
                else:
                    suffix = Path(uploaded.name).suffix or ".mp4"
                    input_path = save_upload(uploaded.getvalue(), suffix)
                with st.spinner("Running YOLO detection and tracking..."):
                    try:
                        output_path, summary = process_video(
                            input_path,
                            model_path,
                            confidence,
                            iou,
                            tracker,
                            int(frame_limit),
                        )
                    except Exception as exc:
                        st.error(f"Processing failed: {exc}")
                    else:
                        st.session_state.output_video = str(output_path)
                        st.session_state.summary = summary
                        st.success("Processing complete.")

    with output_col:
        st.subheader("Output")
        summary = st.session_state.get("summary")
        if summary:
            metric_cols = st.columns(4)
            metric_cols[0].metric("Frames", summary["frames"])
            metric_cols[1].metric("Tracks", summary["unique_tracks"])
            metric_cols[2].metric("Max objects", summary["max_objects"])
            metric_cols[3].metric("Avg objects", summary["average_objects"])
            detail_cols = st.columns(4)
            detail_cols[0].metric("Runtime", f"{summary['processing_seconds']}s")
            detail_cols[1].metric("Processed FPS", summary["processed_fps"])
            detail_cols[2].metric("Source FPS", summary["source_fps"])
            detail_cols[3].metric("Resolution", summary["source_resolution"])

            st.write("Top detected classes")
            if summary["class_counts"]:
                st.bar_chart({"detections": summary["class_counts"]})
            else:
                st.caption("No object classes were detected in this run.")
            if summary["frame_counts"]:
                st.write("Objects per frame")
                st.line_chart(summary["frame_counts"])

        output_video = st.session_state.get("output_video")
        if output_video and Path(output_video).exists():
            video_bytes = Path(output_video).read_bytes()
            st.video(video_bytes)
            st.download_button(
                "Download annotated video",
                data=video_bytes,
                file_name=Path(output_video).name,
                mime="video/mp4",
                use_container_width=True,
            )
            if summary:
                st.download_button(
                    "Download detection report",
                    data=build_report(summary),
                    file_name="object_tracking_report.json",
                    mime="application/json",
                    use_container_width=True,
                )
        else:
            st.info("Processed video will appear here.")


if __name__ == "__main__":
    main()
