"""
Face detection and recognition prediction script.

Modes:
  predict      - Interactive single image prediction
  video        - Video / webcam detection
  fps          - FPS benchmark
  dir_predict  - Batch prediction on a directory of images
"""
import argparse
import os
import time

import cv2
import numpy as np


def get_retinaface():
    """Lazy import to avoid loading models at import time."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from retinaface import Retinaface
    return Retinaface()


def mode_predict(retinaface):
    """Interactive single-image prediction."""
    while True:
        img_path = input("Input image filename (or 'q' to quit): ")
        if img_path.strip().lower() == "q":
            break
        image = cv2.imread(img_path)
        if image is None:
            print(f"Could not read image: {img_path}")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        r_image, _ = retinaface.detect_image(image)
        r_image = cv2.cvtColor(r_image, cv2.COLOR_RGB2BGR)
        output_path = "face.jpg"
        cv2.imwrite(output_path, r_image)
        print(f"Saved result to {output_path}")


def mode_video(retinaface, video_path=0, save_path="", video_fps=25.0):
    """Video / webcam detection."""
    capture = cv2.VideoCapture(video_path)
    out = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        out = cv2.VideoWriter(save_path, fourcc, video_fps, size)

    ref, frame = capture.read()
    if not ref:
        raise ValueError("Failed to read from video source.")

    fps = 0.0
    while True:
        t1 = time.time()
        ref, frame = capture.read()
        if not ref:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        fps = (fps + (1.0 / (time.time() - t1))) / 2
        frame = cv2.putText(
            frame, f"fps= {fps:.2f}", (0, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
        )
        cv2.imshow("video", frame)
        if out:
            out.write(frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    print("Video detection done.")
    capture.release()
    if out:
        out.release()
        print(f"Saved video to {save_path}")
    cv2.destroyAllWindows()


def mode_fps(retinaface, test_interval=100):
    """FPS benchmark."""
    img = cv2.imread("img/obama.jpg")
    if img is None:
        print("Place a test image at img/obama.jpg for FPS benchmark.")
        return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tact_time = retinaface.get_FPS(img, test_interval)
    print(f"{tact_time:.4f} seconds, {1/tact_time:.2f} FPS, @batch_size 1")


def mode_dir_predict(retinaface, input_dir="img/", output_dir="img_out/"):
    """Batch prediction on directory."""
    from tqdm import tqdm

    os.makedirs(output_dir, exist_ok=True)
    img_names = os.listdir(input_dir)
    extensions = (".bmp", ".dib", ".png", ".jpg", ".jpeg", ".pbm", ".pgm", ".ppm", ".tif", ".tiff")

    for img_name in tqdm(img_names):
        if img_name.lower().endswith(extensions):
            image_path = os.path.join(input_dir, img_name)
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            r_image, _ = retinaface.detect_image(image)
            r_image = cv2.cvtColor(r_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(output_dir, img_name), r_image)


def main():
    parser = argparse.ArgumentParser(description="Face detection & recognition prediction")
    parser.add_argument("--mode", choices=["predict", "video", "fps", "dir_predict"], default="predict")
    parser.add_argument("--video-path", default="0", help="Video path or 0 for webcam")
    parser.add_argument("--video-save-path", default="", help="Path to save output video")
    parser.add_argument("--video-fps", type=float, default=25.0)
    parser.add_argument("--test-interval", type=int, default=100)
    parser.add_argument("--input-dir", default="img/")
    parser.add_argument("--output-dir", default="img_out/")
    args = parser.parse_args()

    retinaface = get_retinaface()

    if args.mode == "predict":
        mode_predict(retinaface)
    elif args.mode == "video":
        video_path = int(args.video_path) if args.video_path == "0" else args.video_path
        mode_video(retinaface, video_path, args.video_save_path, args.video_fps)
    elif args.mode == "fps":
        mode_fps(retinaface, args.test_interval)
    elif args.mode == "dir_predict":
        mode_dir_predict(retinaface, args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
