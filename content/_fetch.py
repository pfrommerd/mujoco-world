"""Install the pinned BCRL scene packs into a content package."""

import argparse
import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode, urljoin, urlparse
from urllib.request import Request, urlopen


class _DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}
        self._active = False

    def handle_starttag(self, tag, pairs):
        attrs = dict(pairs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.action = attrs.get("action")
            self._active = True
        if tag == "input" and self._active and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self._active = False


def _open(url):
    return urlopen(Request(url, headers={"User-Agent": "mujoco-world-content"}), timeout=120)


def _download(url, path, size):
    if url.startswith("gdrive://"):
        drive = "https://drive.usercontent.google.com/download"
        url = drive + "?" + urlencode({"id": url[9:], "export": "download", "confirm": "t"})
    response = _open(url)
    if response.headers.get_content_type() == "text/html":
        with response:
            form = _DownloadForm()
            form.feed(response.read(1024 * 1024).decode("utf-8", errors="replace"))
        action = urljoin(url, form.action or "")
        parsed = urlparse(action)
        if not form.action or parsed.scheme != "https" or parsed.hostname not in {
            "drive.google.com", "drive.usercontent.google.com",
        }:
            raise ValueError("Google Drive returned an HTML page without a download link")
        response = _open(action + ("&" if parsed.query else "?") + urlencode(form.fields))
    with response, path.open("wb") as stream:
        total = 0
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > size:
                raise ValueError("Download exceeds the pinned archive size")
            stream.write(chunk)


def _verify(path, bundle):
    if path.stat().st_size != bundle["size"]:
        raise ValueError(f"Expected {bundle['size']} bytes in {path.name}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != bundle["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def _unpack(path, destination):
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            relative = PurePosixPath(item.filename)
            mode = stat.S_IFMT(item.external_attr >> 16)
            if (relative.is_absolute() or not relative.parts or ".." in relative.parts
                or "\\" in item.filename or ":" in item.filename
                or mode not in (0, stat.S_IFDIR, stat.S_IFREG)
                or relative == PurePosixPath(".archive-sha256")):
                raise ValueError(f"Unsafe ZIP member {item.filename!r}")
            output = destination.joinpath(*relative.parts)
            if item.is_dir():
                output.mkdir(parents=True, exist_ok=True)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, output.open("xb") as stream:
                    shutil.copyfileobj(source, stream)


def fetch(package, archives=None):
    bundles = json.loads((package / "assets.json").read_text())
    asset_dir = package / "assets"
    asset_dir.mkdir(exist_ok=True)
    for name, bundle in bundles.items():
        destination = asset_dir / name
        marker = destination / ".archive-sha256"
        if marker.is_file() and marker.read_text().strip() == bundle["sha256"]:
            print(f"{package.name}/{name} is already installed", flush=True)
            continue
        if destination.exists():
            raise ValueError(f"{destination} exists without the expected asset version. Move it aside and retry.")
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=asset_dir) as tmp:
            stage = Path(tmp)
            archive = stage / bundle["file"]
            candidate = archives / bundle["file"] if archives is not None else None
            if candidate is not None and candidate.exists():
                archive = candidate
                _verify(archive, bundle)
            else:
                if not bundle["urls"]:
                    raise ValueError(f"No download URLs for {name}")
                for url in bundle["urls"]:
                    print(f"Downloading {package.name}/{name} ({bundle['size']:,} bytes)", flush=True)
                    try:
                        _download(url, archive, bundle["size"])
                        _verify(archive, bundle)
                        break
                    except (OSError, ValueError) as error:
                        failure = error
                else:
                    raise ValueError(f"Could not fetch {name}: {failure}") from failure
            extracted = stage / "unpacked"
            extracted.mkdir()
            _unpack(archive, extracted)
            (extracted / marker.name).write_text(bundle["sha256"] + "\n")
            try:
                extracted.rename(destination)
            except OSError:
                if not marker.is_file() or marker.read_text().strip() != bundle["sha256"]:
                    raise
        print(f"Installed {package.name}/{name}", flush=True)


def main(packages):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Use matching pinned ZIPs from this directory when available")
    args = parser.parse_args()
    try:
        for package in packages:
            fetch(package, args.archives)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
