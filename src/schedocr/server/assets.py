"""The web interface's files (``web/``), read once at start; no request can reach another file."""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent / "web"
INDEX = "index.html"
# a second barrier: web/render.js already inserts what a document says as text only
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; "
    "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
TYPES = {".js": "text/javascript", ".woff2": "font/woff2"}


@dataclass(frozen=True, slots=True)
class Asset:
    data: bytes
    media_type: str
    etag: str


def load_assets(root: Path = ROOT) -> dict[str, Asset]:
    """The files by their path below ``root``."""
    assets = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            guess = TYPES.get(path.suffix) or mimetypes.guess_type(path.name)[0]
            assets[path.relative_to(root).as_posix()] = Asset(
                data, guess or "application/octet-stream", hashlib.sha256(data).hexdigest()[:16]
            )
    return assets
