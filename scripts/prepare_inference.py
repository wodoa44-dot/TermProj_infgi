"""Prepare only the official checkpoint for optional new-image inference.

The source and browser samples are already in Git. This explicit developer
setup does not replace published demo geometry or contact the dataset host.
Inference never invokes this downloader automatically.
"""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from floorplan_backend.download_assets import download_weights
    from floorplan_backend.recognition_service import validated_profile
    weight=download_weights()
    print("Official checkpoint SHA256 verified: "+weight["sha256"])
    profile,note=validated_profile()
    print(note)
    print("Optional inference is ready. Run python dev_server.py")


if __name__=="__main__":main()
