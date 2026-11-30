"""Question groups in the Objev-Bench format (one JSON object per line, see docs/DATA.md)."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def media(group, root, video_frames=8):
    """The frames a question group shows and their frame numbers ([None] for an image)."""
    evidence = group["evidence"]
    path = Path(root) / evidence["path"]
    if group["modality"] == "image":
        return [Image.open(path).convert("RGB")], [None]
    numbers = np.linspace(evidence["start_frame"], evidence["end_frame"], video_frames).round().astype(int).tolist()
    capture = cv2.VideoCapture(str(path))
    frames = []
    for number in numbers:
        capture.set(cv2.CAP_PROP_POS_FRAMES, number)
        ok, pixels = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot decode {path}, frame {number}")
        frames.append(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))
    capture.release()
    return frames, numbers


def arguments(group, item, frames, numbers):
    """Objev.encode / Objev.score arguments of one question of a group."""
    regions = group["evidence"]["regions"]

    def obj(key):
        return {"box": regions[key]["bbox"], "frame": numbers.index(regions[key]["frame"])}

    return dict(frames=frames, question=item["query"],
                options=[obj(c["region"]) if "region" in c else c["text"] for c in item["choices"]],
                references={label: obj(key) for label, key in item["query_regions"].items()},
                times=[n / group["evidence"]["fps"] for n in numbers] if group["modality"] == "video" else None)
