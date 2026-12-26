"""Downloading speech models once and keeping them on this computer."""

import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from . import StudioError

_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"


def cache_dir() -> Path:
    return Path(os.environ.get("FACELESS_CACHE", Path.home() / ".cache" / "faceless-studio"))


def fetch(release_path: str, what: str, progress=lambda stage, fraction: None) -> Path:
    """Return a model file, or the folder unpacked from a .tar.bz2, downloading it the first time."""
    archived = release_path.endswith(".tar.bz2")
    name = release_path.rsplit("/", 1)[-1].removesuffix(".tar.bz2")
    target = cache_dir() / name
    if target.exists():
        return target
    cache_dir().mkdir(parents=True, exist_ok=True)
    # Work beside the target and rename, so a cut-off download is never used.
    with tempfile.TemporaryDirectory(dir=cache_dir()) as tmp:
        download = Path(tmp) / "download"
        try:
            with urllib.request.urlopen(_RELEASES + release_path, timeout=60) as response:
                total = int(response.headers.get("Content-Length", 0))
                done = 0
                with download.open("wb") as out:
                    while block := response.read(1 << 20):
                        out.write(block)
                        done += len(block)
                        progress(f"Downloading {what} (first time only)", done / total if total else 0)
            if total and done != total:
                raise OSError("the download was cut off")
            if archived:
                progress(f"Unpacking {what}", 0)
                with tarfile.open(download) as tar:
                    tar.extractall(tmp, filter="data")
        except (OSError, tarfile.TarError) as error:
            raise StudioError(f"Could not download the {what}: {error}. Try again.") from error
        shutil.move(Path(tmp) / name if archived else download, target)
    return target
