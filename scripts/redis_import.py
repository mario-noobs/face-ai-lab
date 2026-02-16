"""
(Legacy) Import face encodings from .npy files into Redis.

This script is kept for reference only. The production system
now uses MySQL (via backend-service) instead of Redis.

Usage:
    python scripts/redis_import.py --backbone mobilenet \
        --redis-host localhost --redis-port 6379
"""
import argparse

import numpy as np
import redis


def main():
    parser = argparse.ArgumentParser(description="Import face encodings to Redis (legacy)")
    parser.add_argument("--backbone", default="mobilenet", choices=["mobilenet", "inception_resnetv1"])
    parser.add_argument("--data-dir", default="model_weights/", help="Directory containing .npy files")
    parser.add_argument("--redis-host", default="localhost")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--redis-password", default="")
    parser.add_argument("--redis-key", default=None, help="Redis hash key (default: {backbone}_face_data)")
    args = parser.parse_args()

    redis_key = args.redis_key or f"{args.backbone}_face_data"

    encodings = np.load(f"{args.data_dir}/{args.backbone}_face_encoding.npy")
    names = np.load(f"{args.data_dir}/{args.backbone}_names.npy")

    r = redis.StrictRedis(
        host=args.redis_host,
        port=args.redis_port,
        password=args.redis_password or None,
        decode_responses=False,
    )
    r.ping()
    print(f"Connected to Redis at {args.redis_host}:{args.redis_port}")

    for name, encoding in zip(names, encodings):
        r.hset(redis_key, name, encoding.tobytes())

    print(f"Imported {len(names)} encodings into Redis key '{redis_key}'")


if __name__ == "__main__":
    main()
