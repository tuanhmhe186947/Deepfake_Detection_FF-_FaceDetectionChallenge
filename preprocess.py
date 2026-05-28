import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract lip-region frame sequences from real/fake video folders."
    )
    parser.add_argument("--dataset-dir", required=True, help="Root folder containing class folders.")
    parser.add_argument("--predictor-path", required=True, help="Path to dlib 68-point landmark model.")
    parser.add_argument("--output", default="data/lip_data_checkpoint.npz")
    parser.add_argument("--labels", nargs="+", default=["fake=0", "real=1"])
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--bbox-margin", type=float, default=0.25)
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--on-error", choices=["skip", "zero"], default="skip")
    parser.add_argument("--save-lip-images-dir", default=None)
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".mp4", ".avi", ".mov", ".mkv"],
        help="Video file extensions to include.",
    )
    return parser.parse_args()


def parse_label_map(label_specs):
    label_map = {}
    for spec in label_specs:
        if "=" not in spec:
            raise ValueError(f"Invalid label spec '{spec}'. Expected format: class_name=integer.")
        name, value = spec.split("=", 1)
        label_map[name] = int(value)
    return label_map


def load_vision_dependencies():
    try:
        import cv2
        import dlib
    except ImportError as exc:
        raise ImportError(
            "preprocess.py requires opencv-python and dlib. "
            "Install them with `pip install -r requirements-preprocess.txt`."
        ) from exc
    return cv2, dlib


def list_videos(dataset_dir, label_map, extensions, limit_per_class=None):
    dataset_dir = Path(dataset_dir)
    extensions = {extension.lower() for extension in extensions}

    samples = []
    for class_name, label in label_map.items():
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            print(f"Warning: class folder not found: {class_dir}")
            continue

        videos = [
            path
            for path in sorted(class_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in extensions
        ]
        if limit_per_class is not None:
            videos = videos[:limit_per_class]

        print(f"{class_name}: {len(videos)} videos")
        samples.extend((path, label, class_name) for path in videos)

    if not samples:
        raise FileNotFoundError(f"No videos found under {dataset_dir}.")
    return samples


def largest_face(faces):
    if len(faces) == 0:
        return None
    return max(faces, key=lambda rect: rect.width() * rect.height())


def padded_bbox(points, frame_width, frame_height, margin):
    x_min = int(points[:, 0].min())
    y_min = int(points[:, 1].min())
    x_max = int(points[:, 0].max())
    y_max = int(points[:, 1].max())

    width = x_max - x_min
    height = y_max - y_min
    pad_x = int(width * margin)
    pad_y = int(height * margin)

    x_min = max(0, x_min - pad_x)
    y_min = max(0, y_min - pad_y)
    x_max = min(frame_width, x_max + pad_x)
    y_max = min(frame_height, y_max + pad_y)
    return x_min, y_min, x_max, y_max


def zero_sequence(max_frames, image_size):
    return np.zeros((max_frames, image_size, image_size, 3), dtype=np.uint8)


def extract_lip_sequence(
    video_path,
    detector,
    predictor,
    cv2,
    max_frames=10,
    image_size=64,
    bbox_margin=0.25,
    save_lip_images_dir=None,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    lip_frames = []
    frame_index = 0
    save_lip_images_dir = Path(save_lip_images_dir) if save_lip_images_dir else None
    if save_lip_images_dir:
        save_lip_images_dir.mkdir(parents=True, exist_ok=True)

    while len(lip_frames) < max_frames:
        success, frame_bgr = cap.read()
        if not success:
            break

        frame_height, frame_width = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        face = largest_face(detector(gray))

        if face is None:
            lip_frames.append(np.zeros((image_size, image_size, 3), dtype=np.uint8))
            frame_index += 1
            continue

        landmarks = predictor(gray, face)
        lip_points = np.asarray(
            [(landmarks.part(i).x, landmarks.part(i).y) for i in range(48, 68)],
            dtype=np.int32,
        )
        x_min, y_min, x_max, y_max = padded_bbox(
            lip_points,
            frame_width=frame_width,
            frame_height=frame_height,
            margin=bbox_margin,
        )

        if x_max <= x_min or y_max <= y_min:
            lip_frames.append(np.zeros((image_size, image_size, 3), dtype=np.uint8))
            frame_index += 1
            continue

        lip_bgr = frame_bgr[y_min:y_max, x_min:x_max]
        lip_bgr = cv2.resize(lip_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
        lip_rgb = cv2.cvtColor(lip_bgr, cv2.COLOR_BGR2RGB)
        lip_frames.append(lip_rgb)

        if save_lip_images_dir:
            image_name = f"{Path(video_path).stem}_frame_{frame_index:04d}.jpg"
            cv2.imwrite(str(save_lip_images_dir / image_name), lip_bgr)

        frame_index += 1

    cap.release()

    if len(lip_frames) < max_frames:
        missing = max_frames - len(lip_frames)
        lip_frames.extend(
            [np.zeros((image_size, image_size, 3), dtype=np.uint8) for _ in range(missing)]
        )

    return np.stack(lip_frames[:max_frames]).astype(np.uint8)


def main():
    args = parse_args()
    label_map = parse_label_map(args.labels)
    cv2, dlib = load_vision_dependencies()

    predictor_path = Path(args.predictor_path)
    if not predictor_path.exists():
        raise FileNotFoundError(f"Landmark predictor not found: {predictor_path}")

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    samples = list_videos(args.dataset_dir, label_map, args.extensions, args.limit_per_class)

    lip_sequences = []
    labels = []
    video_paths = []
    class_names = []

    for index, (video_path, label, class_name) in enumerate(samples, start=1):
        print(f"[{index}/{len(samples)}] {class_name}: {video_path.name}")
        try:
            sequence = extract_lip_sequence(
                video_path=video_path,
                detector=detector,
                predictor=predictor,
                cv2=cv2,
                max_frames=args.max_frames,
                image_size=args.image_size,
                bbox_margin=args.bbox_margin,
                save_lip_images_dir=args.save_lip_images_dir,
            )
        except Exception as exc:
            print(f"  Error: {exc}")
            if args.on_error == "skip":
                continue
            sequence = zero_sequence(args.max_frames, args.image_size)

        lip_sequences.append(sequence)
        labels.append(label)
        video_paths.append(str(video_path))
        class_names.append(class_name)

    if not lip_sequences:
        raise RuntimeError("No samples were processed successfully.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        lip_frames=np.stack(lip_sequences),
        labels=np.asarray(labels, dtype=np.int64),
        video_paths=np.asarray(video_paths),
        class_names=np.asarray(class_names),
    )

    unique_labels, counts = np.unique(labels, return_counts=True)
    distribution = {int(label): int(count) for label, count in zip(unique_labels, counts)}
    print(f"Saved dataset: {output_path}")
    print(f"lip_frames shape: {np.stack(lip_sequences).shape}")
    print(f"Label distribution: {distribution}")


if __name__ == "__main__":
    main()
