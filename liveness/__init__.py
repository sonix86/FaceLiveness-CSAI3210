"""Coursework project for passive, local face liveness classification."""

from pathlib import Path


APP_VERSION = "4"
BASE_CHECKPOINT = Path("runs/best.pt")
LIVE_CHECKPOINT = Path("runs/liveness-v3.pt")
DISTANCE_CHECKPOINT = Path("runs/liveness-v3-distance.pt")
