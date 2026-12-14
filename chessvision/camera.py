"""Video sources: the laptop webcam or a phone running the IP Webcam app.

Based on the team's original ``src/vision/camera.py`` (phone stream via IP
Webcam). On Android, install IP Webcam, tap *Start server*, and use the
address it shows (e.g. ``192.168.1.5:8080``). Phone and laptop must be on the
same Wi-Fi network.

IP Webcam endpoints used:

* ``/video``     - MJPEG stream (live preview)
* ``/shot.jpg``  - one full-resolution JPEG (best for recognition)
"""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Optional, Union
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

DEFAULT_PORT = 8080


def ip_webcam_base(address: str) -> str:
    """Normalise what the user typed into ``http://host:port``.

    Accepts ``192.168.1.5``, ``192.168.1.5:8080``, ``http://192.168.1.5:8080/``
    or a full ``.../video`` / ``.../shot.jpg`` URL.
    """
    address = address.strip()
    if not address:
        raise ValueError("Enter the address shown in the IP Webcam app")
    if "://" not in address:
        address = "http://" + address
    parts = urlsplit(address)
    if parts.scheme not in ("http", "https"):
        raise ValueError("Address must start with http:// or https://")
    if not parts.hostname:
        raise ValueError(f"No host in {address!r}")
    netloc = parts.netloc if parts.port else f"{parts.netloc}:{DEFAULT_PORT}"
    return urlunsplit((parts.scheme, netloc, "", "", ""))


def ip_webcam_video_url(address: str) -> str:
    return ip_webcam_base(address) + "/video"


def ip_webcam_shot_url(address: str) -> str:
    return ip_webcam_base(address) + "/shot.jpg"


def open_camera(source: Union[int, str]) -> cv2.VideoCapture:
    """Open a video source: an int webcam index, or a stream URL.

    Raises RuntimeError if the source can't be opened.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def grab_ip_webcam_photo(address: str, timeout: float = 5.0) -> np.ndarray:
    """Fetch one full-resolution photo from IP Webcam as a BGR image."""
    url = ip_webcam_shot_url(address)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not reach the phone at {url}: {exc}") from exc
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"{url} did not return an image")
    return img


def read_frame(cap: cv2.VideoCapture) -> Optional[np.ndarray]:
    ok, frame = cap.read()
    return frame if ok else None


if __name__ == "__main__":  # quick standalone viewer, like the original module
    import sys

    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    src: Union[int, str] = int(arg) if arg.isdigit() else ip_webcam_video_url(arg)
    cap = open_camera(src)
    while True:
        frame = read_frame(cap)
        if frame is None:
            print("Stream ended or frame could not be read.")
            break
        cv2.imshow("ChessVision", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
