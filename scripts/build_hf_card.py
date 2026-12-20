"""Build the Hugging Face model card from README.md.

    python scripts/build_hf_card.py            # writes dist/hf/README.md + dist/hf/assets/meerkat.png
    hf upload khkstudios/Meerkat dist/hf . --commit-message "Update model card"

README.md stays the single source of documentation. This script only adds what the Hub needs:
YAML metadata (licence, tags shown as chips, thumbnail), a raster copy of the pixel-art sprite
(social previews need PNG), a short "On the Hub" section listing the upstream weights, and
absolute GitHub links for files that aren't uploaded to the Hub repo.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "hf"
GITHUB = "https://github.com/khkstudios/meerkat"
HUB_REPO = "khkstudios/Meerkat"
SPRITE_SCALE = 10

FRONTMATTER = f"""\
---
license: mit
language:
  - en
thumbnail: https://huggingface.co/{HUB_REPO}/resolve/main/assets/meerkat.png
tags:
  - computer-vision
  - face-recognition
  - face-detection
  - face-tracking
  - face-verification
  - liveness-detection
  - anti-spoofing
  - hand-tracking
  - gesture-recognition
  - pose-estimation
  - bike-fit
  - distance-estimation
  - real-time
  - webcam
  - edge
  - privacy
  - opencv
  - onnx
  - mediapipe
  - yunet
  - sface
  - auraface
  - minifasnet
  - kalman-filter
  - python
  - macos
  - pixel-art
---
"""

# Weights meerkat downloads at install time (mirrors meerkat/fetch.py). None are stored in this repo.
HUB_SECTION = f"""\
## On the Hub

This repository holds the model card. The code, tests and issue tracker live on
[GitHub]({GITHUB}), so install from there. No weights are redistributed here:
`meerkat fetch-models` downloads each one from its original publisher and checks it against a
pinned SHA-256.

| Model | Task | Source | Licence |
|---|---|---|---|
| YuNet 2026may / 2023mar | face detection + 5 landmarks | [pollen-robotics/face_detection_yunet_2026may](https://huggingface.co/pollen-robotics/face_detection_yunet_2026may), [opencv/face_detection_yunet](https://huggingface.co/opencv/face_detection_yunet) | MIT |
| SFace 2021dec | face embeddings (128-d) | [opencv/face_recognition_sface](https://huggingface.co/opencv/face_recognition_sface) | Apache-2.0 |
| AuraFace-v1 (optional) | face embeddings (512-d) | [fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) | Apache-2.0 |
| MiniFASNetV2 | liveness / anti-spoofing | [facenox/face-antispoof-onnx](https://github.com/facenox/face-antispoof-onnx) | Apache-2.0 code; weights trained on CelebA-Spoof (non-commercial research only) |
| HandLandmarker v1 | 21-point hand tracking | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | Apache-2.0 |
| PoseLandmarker heavy / full v1 | body pose (bike fit) | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Apache-2.0 |

meerkat's own code is MIT. Commercial use also depends on the licences above, in particular
the liveness weights.

"""


def sprite_png(svg: Path, scale: int) -> np.ndarray:
    """Rasterise the 1-px-rect pixel-art SVG exactly, nearest-neighbour, transparent background."""
    text = svg.read_text()
    w, h = (int(float(v)) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', text).groups())
    img = np.zeros((h, w, 4), np.uint8)
    rect = re.compile(r'<rect x="(\d+)" y="(\d+)" width="(\d+)" height="(\d+)" fill="#([0-9a-fA-F]{6})"/>')
    for x, y, rw, rh, hexcol in rect.findall(text):
        r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
        img[int(y):int(y) + int(rh), int(x):int(x) + int(rw)] = (b, g, r, 255)  # OpenCV is BGRA
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)


def card_body(readme: str) -> str:
    body = readme.replace('src="assets/meerkat.svg"', 'src="assets/meerkat.png"')
    # Files that live only on GitHub: link there instead of to a missing Hub file.
    for name in ("RESEARCH.md", "TESTING.md", "LICENSE"):
        body = body.replace(f"]({name})", f"]({GITHUB}/blob/main/{name})")
        body = body.replace(f'href="{name}"', f'href="{GITHUB}/blob/main/{name}"')
    if "\n## Setup" not in body:
        sys.exit("README.md has no '## Setup' heading; can't place the Hub section")
    return body.replace("\n## Setup", "\n" + HUB_SECTION + "## Setup", 1)


def main() -> None:
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    png = sprite_png(ROOT / "assets" / "meerkat.svg", SPRITE_SCALE)
    cv2.imwrite(str(OUT / "assets" / "meerkat.png"), png)
    card = FRONTMATTER + "\n" + card_body((ROOT / "README.md").read_text())
    (OUT / "README.md").write_text(card)
    print(f"wrote {OUT / 'README.md'} and {OUT / 'assets' / 'meerkat.png'} ({png.shape[1]}x{png.shape[0]})")


if __name__ == "__main__":
    main()
