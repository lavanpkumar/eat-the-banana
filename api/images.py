"""Server-side image intake (FR-01 belt-and-braces, P7).

The client is required to bake in EXIF orientation and strip GPS before upload,
but the server cannot assume a well-behaved client: an unrotated portrait photo
centre-crops to the wrong region, and a GPS tag that arrives is a privacy
problem whether or not the client meant to send it. So we redo both here, and
re-encode from raw pixels — which drops every EXIF tag by construction.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from api.taxonomy import AppError, ErrorCode

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_EDGE_PX = 1024  # matches the client-side downscale in FR-01


def decode(data: bytes) -> Image.Image:
    if not data:
        raise AppError(ErrorCode.IMAGE_UNREADABLE, "empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise AppError(
            ErrorCode.IMAGE_UNREADABLE, f"upload exceeds {MAX_UPLOAD_BYTES} bytes"
        )
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise AppError(ErrorCode.IMAGE_UNREADABLE, str(exc)) from exc

    # Bake rotation into the pixels; everything downstream centre-crops.
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def normalize(image: Image.Image, max_edge: int = MAX_EDGE_PX) -> Image.Image:
    if max(image.size) > max_edge:
        image = image.copy()
        image.thumbnail((max_edge, max_edge), Image.LANCZOS)
    return image


def store(image: Image.Image, directory: str | Path, check_id: str) -> str:
    """Persist without metadata. `Image.save` on a converted copy writes no EXIF."""
    path = Path(directory) / f"{check_id}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=85)
    return str(path)


def delete(image_uri: str | None) -> bool:
    if not image_uri:
        return False
    path = Path(image_uri)
    if path.exists():
        path.unlink()
        return True
    return False
