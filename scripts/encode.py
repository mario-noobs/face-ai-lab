"""
Encode a face dataset into numpy embeddings.

Usage:
    python scripts/encode.py --dataset-dir data/face_dataset/ --output-dir model_weights/

Image naming convention: Name_1.jpg, Name_2.jpg, ...
The part before the first underscore is used as the identity name.
"""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="Encode face dataset into embeddings")
    parser.add_argument("--dataset-dir", default="data/face_dataset/", help="Directory of face images")
    parser.add_argument("--output-dir", default="model_weights/", help="Output directory for .npy files")
    parser.add_argument("--backbone", default="mobilenet", choices=["mobilenet", "inception_resnetv1"])
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from retinaface import Retinaface

    if not os.path.isdir(args.dataset_dir):
        print(f"Dataset directory not found: {args.dataset_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    retinaface = Retinaface(1)

    list_dir = os.listdir(args.dataset_dir)
    if not list_dir:
        print(f"No images found in {args.dataset_dir}")
        sys.exit(1)

    image_paths = []
    names = []
    for name in list_dir:
        image_paths.append(os.path.join(args.dataset_dir, name))
        names.append(name.split("_")[0])

    print(f"Encoding {len(image_paths)} images...")
    retinaface.encode_face_dataset(image_paths, names)
    print(f"Encoding complete. Check {args.output_dir} for output files.")


if __name__ == "__main__":
    main()
