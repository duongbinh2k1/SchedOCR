"""The web interface's files (``web/``), read once when the server starts: what is not in the
folder then is not served, whatever a request asks for. They are plain files, no build step;
KaTeX (``web/vendor/katex``, MIT) draws the formulas."""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent / "web"
INDEX = "index.html"
# The page runs its own scripts only and talks to this server only: what a document says is
# shown as text (web/render.js), and could not load or run anything if it were not.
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
    """By path below ``root``."""
    assets = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            guess = TYPES.get(path.suffix) or mimetypes.guess_type(path.name)[0]
            assets[path.relative_to(root).as_posix()] = Asset(
                data, guess or "application/octet-stream", hashlib.sha256(data).hexdigest()[:16]
            )
    return assets
