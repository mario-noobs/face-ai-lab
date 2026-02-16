"""
Upload trained model weights to S3/MinIO for use by face-ai-service.

face-ai-service downloads these weights at startup via its ModelStore.

Usage:
    python scripts/upload_models_to_s3.py \
        --endpoint http://localhost:9000 \
        --access-key admin \
        --secret-key 123456789 \
        --bucket face-models \
        --weights-dir model_weights/
"""
import argparse
import os
import sys

import boto3
from botocore.exceptions import ClientError

# Files to upload and their S3 keys
MODEL_FILES = {
    "Retinaface_mobilenet0.25.pth": "models/Retinaface_mobilenet0.25.pth",
    "Retinaface_resnet50.pth": "models/Retinaface_resnet50.pth",
    "facenet_mobilenet.pth": "models/facenet_mobilenet.pth",
    "facenet_inception_resnetv1.pth": "models/facenet_inception_resnetv1.pth",
}


def ensure_bucket(s3_client, bucket_name):
    """Create bucket if it doesn't exist."""
    try:
        s3_client.head_bucket(Bucket=bucket_name)
        print(f"Bucket '{bucket_name}' already exists.")
    except ClientError:
        s3_client.create_bucket(Bucket=bucket_name)
        print(f"Created bucket '{bucket_name}'.")


def upload_file(s3_client, bucket, local_path, s3_key):
    """Upload a single file to S3."""
    file_size = os.path.getsize(local_path)
    size_mb = file_size / (1024 * 1024)
    print(f"  Uploading {os.path.basename(local_path)} ({size_mb:.1f} MB) -> s3://{bucket}/{s3_key}")
    s3_client.upload_file(local_path, bucket, s3_key)
    print(f"  Done.")


def main():
    parser = argparse.ArgumentParser(description="Upload model weights to S3/MinIO")
    parser.add_argument("--endpoint", required=True, help="S3 endpoint URL (e.g., http://localhost:9000)")
    parser.add_argument("--access-key", required=True, help="S3 access key")
    parser.add_argument("--secret-key", required=True, help="S3 secret key")
    parser.add_argument("--bucket", default="face-models", help="S3 bucket name")
    parser.add_argument("--weights-dir", default="model_weights/", help="Local directory containing .pth files")
    parser.add_argument("--region", default="us-east-1", help="S3 region")
    args = parser.parse_args()

    if not os.path.isdir(args.weights_dir):
        print(f"Weights directory not found: {args.weights_dir}")
        sys.exit(1)

    s3_client = boto3.client(
        "s3",
        endpoint_url=args.endpoint,
        aws_access_key_id=args.access_key,
        aws_secret_access_key=args.secret_key,
        region_name=args.region,
    )

    ensure_bucket(s3_client, args.bucket)

    uploaded = 0
    skipped = 0
    for filename, s3_key in MODEL_FILES.items():
        local_path = os.path.join(args.weights_dir, filename)
        if os.path.isfile(local_path):
            upload_file(s3_client, args.bucket, local_path, s3_key)
            uploaded += 1
        else:
            print(f"  Skipping {filename} (not found in {args.weights_dir})")
            skipped += 1

    print(f"\nUpload complete: {uploaded} uploaded, {skipped} skipped.")


if __name__ == "__main__":
    main()
