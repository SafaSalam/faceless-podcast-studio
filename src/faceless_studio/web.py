"""The local drag-and-drop page. It only answers this computer."""

import json
import re
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import StudioError
from .artwork import FONTS
from .captions import parse_srt
from .pipeline import Options, make

TYPES = {".mp4": "video/mp4", ".mp3": "audio/mpeg", ".srt": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8"}
MAX_JSON = 20 << 20


class Episode:
    def __init__(self, folder: Path):
        self.folder = folder
        self.audio: Path | None = None
        self.cover: Path | None = None
        self.intro: Path | None = None
        self.outro: Path | None = None
        self.guest: Path | None = None
        self.lined_up = True
        self.settings: dict = {}
        self.state = "new"  # new, working, done, failed
        self.stage, self.fraction, self.error, self.clips = "", 0.0, "", []
        self.trimmed: dict | None = None
        self.newer_notes = False

    def status(self) -> dict:
        return {"state": self.state, "stage": self.stage, "fraction": self.fraction, "error": self.error,
                "clips": self.clips, "audio": self.trimmed, "newer_notes": self.newer_notes, "lined_up": self.lined_up,
                "full": self.state == "done" and (self.folder / "full.mp4").is_file(),
                "folder": str(self.folder)}


class Studio(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, folder: Path, port: int, maker=make):
        super().__init__(("127.0.0.1", port), Handler)
        self.folder, self.maker = folder, maker
        self.episodes: dict[str, Episode] = {}
        self.rendering = threading.Lock()  # one episode at a time; each uses every core
        self.changing = threading.Lock()

    def new_episode(self, title: str) -> str:
        slug = re.sub(r"[^\w]+", "-", title.lower()).strip("-_")[:50] or "episode"
        with self.changing:
            folder, n = self.folder / slug, 2
            while folder.exists():
                folder, n = self.folder / f"{slug}-{n}", n + 1
            folder.mkdir(parents=True)
            key = secrets.token_hex(8)
            self.episodes[key] = Episode(folder)
        return key

    def start(self, episode: Episode) -> None:
        def report(stage, fraction):
            episode.stage, episode.fraction = stage, fraction

        def work():
            with self.rendering:
                try:
                    s = episode.settings
                    result = self.maker(Options(
                        episode.audio, episode.folder, s.get("title", ""), s.get("show", ""), episode.cover,
                        clips=s["clips"], clip_times=s["clip_times"], full=s["full"],
                        clean=s["clean"], intro=episode.intro if s["clean"] else None,
                        outro=episode.outro if s["clean"] else None,
                        speakers=s["speakers"], guests=[episode.guest] if episode.guest else [],
                        guest_delays=s["delays"] if episode.guest else []), report)
                    episode.clips, episode.trimmed = result["clips"], result["audio"]
                    episode.lined_up = result["lined_up"]
                    episode.newer_notes, episode.state = result["newer_notes"], "done"
                except StudioError as error:
                    episode.error, episode.state = str(error), "failed"
                except Exception as error:  # the page must hear about it, whatever it was
                    episode.error, episode.state = f"Something unexpected went wrong: {error}", "failed"

        with self.changing:
            if episode.state == "working":
                raise StudioError("This episode is already being made.")
            episode.state, episode.stage, episode.fraction, episode.error = "working", "Waiting to start", 0.0, ""
        threading.Thread(target=work, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    server: Studio

    def log_message(self, *args):
        pass

    def reply(self, status: int, body: bytes, kind: str, **headers) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, status: int = 200) -> None:
        self.reply(status, json.dumps(data).encode(), "application/json")

    def trusted(self) -> bool:
        """Refuse other websites that try to reach this page through the browser."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)

    def handle_request(self) -> None:
        try:
            if not self.trusted():
                self.close_connection = True
                return self.json({"error": "Not allowed."}, 403)
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/")]
            self.route(parts, parse_qs(url.query))
        except StudioError as error:
            self.close_connection = True  # any unread upload is dropped with it
            self.json({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_GET = do_POST = do_PUT = handle_request

    def length(self) -> int:
        try:
            return max(0, int(self.headers.get("Content-Length", "")))
        except ValueError:
            raise StudioError("The upload has no size.") from None

    def body(self) -> dict:
        size = self.length()
        if size > MAX_JSON:
            raise StudioError("That is too large.")
        try:
            data = json.loads(self.rfile.read(size) or b"{}")
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise StudioError("The request could not be read.")
        return data

    def route(self, parts: list[str], query: dict) -> None:
        match self.command, parts:
            case "GET", [""]:
                page = (Path(__file__).parent / "page.html").read_bytes()
                return self.reply(200, page, "text/html; charset=utf-8")
            case "GET", ["fonts", ("Inter-ExtraBold.otf" | "Inter-SemiBold.otf") as name]:
                return self.reply(200, (FONTS / name).read_bytes(), "font/otf")
            case "POST", ["episodes"]:
                return self.json({"id": self.server.new_episode(str(self.body().get("title", "")))})
            case _, ["episodes", key, *rest] if key in self.server.episodes:
                return self.episode(self.server.episodes[key], rest, query)
        self.close_connection = True
        self.json({"error": "Not found."}, 404)

    def episode(self, episode: Episode, rest: list[str], query: dict) -> None:
        match self.command, rest:
            case "GET", []:
                return self.json(episode.status())
            case "PUT", [("audio" | "cover" | "intro" | "outro" | "guest") as kind]:
                return self.upload(episode, kind, query.get("name", [""])[0])
            case "PUT", ["notes"]:
                text = str(self.body().get("text", ""))
                (episode.folder / "show-notes.txt").write_text(text, encoding="utf-8")
                return self.json({"ok": True})
            case "POST", ["make"]:
                return self.make(episode)
            case "GET", ["files", name] if re.fullmatch(r"full\.mp4|episode\.mp3|clip-\d+\.mp4|captions\.srt|transcript\.txt|show-notes(-new)?\.txt|ai-prompt\.txt", name):
                path = episode.folder / name
                if path.is_file():
                    return self.send_file(path, "download" in query)
        self.close_connection = True
        self.json({"error": "Not found."}, 404)

    def upload(self, episode: Episode, kind: str, name: str) -> None:
        if episode.state == "working":
            raise StudioError("This episode is being made. Wait for it to finish.")
        suffix = Path(name).suffix.lower()
        target = episode.folder / (kind + (suffix if re.fullmatch(r"\.\w{1,5}", suffix) else ""))
        left = self.length()
        with target.open("wb") as out:
            while left and (block := self.rfile.read(min(left, 1 << 20))):
                out.write(block)
                left -= len(block)
        if left:
            target.unlink()
            raise StudioError("The upload was cut off.")
        setattr(episode, kind, target)
        self.json({"ok": True})

    def make(self, episode: Episode) -> None:
        data = self.body()
        if episode.audio is None:
            raise StudioError("Add a recording first.")
        if episode.state == "working":
            raise StudioError("This episode is already being made.")
        try:
            clips = min(20, max(0, int(data.get("clips", 3))))
        except (TypeError, ValueError):
            raise StudioError("The number of clips is not a number.") from None
        try:
            delays = [float(data["guest_delay"])] if str(data.get("guest_delay", "")).strip() else []
        except ValueError:
            raise StudioError("The guest's delay is not a number of seconds.") from None
        times = [t.strip() for t in re.split(r"[,\n]", str(data.get("clip_times", ""))) if t.strip()]
        if "captions" in data:
            text = str(data["captions"])
            parse_srt(text)  # complain before replacing the good captions
            (episode.folder / "captions.srt").write_text(text, encoding="utf-8")
        without = data.get("without")
        for kind in ("cover", "intro", "outro", "guest"):  # files the person has since taken off the page
            if isinstance(without, list) and kind in without:
                setattr(episode, kind, None)
        episode.settings = {"title": str(data.get("title", ""))[:200], "show": str(data.get("show", ""))[:200],
                            "clips": clips, "clip_times": times, "full": bool(data.get("full", True)),
                            "clean": bool(data.get("clean", False)), "delays": delays,
                            "speakers": str(data.get("speakers", ""))[:400].split(",")}
        if not episode.settings["full"]:
            (episode.folder / "full.mp4").unlink(missing_ok=True)
        self.server.start(episode)
        self.json({"ok": True})

    def send_file(self, path: Path, download: bool) -> None:
        """Send a file, or the part a video player asks for when skipping."""
        size = path.stat().st_size
        first, last, status = 0, size - 1, 200
        if wanted := re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")):
            first = int(wanted[1])
            last = min(int(wanted[2]) if wanted[2] else last, last)
            if first > last:
                return self.reply(416, b"", "text/plain", Content_Range=f"bytes */{size}")
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", TYPES[path.suffix])
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        with path.open("rb") as file:
            file.seek(first)
            left = last - first + 1
            while left and (block := file.read(min(left, 1 << 20))):
                self.wfile.write(block)
                left -= len(block)


def serve(folder: Path, port: int, open_browser: bool) -> None:
    try:
        studio = Studio(folder.expanduser().resolve(), port)
    except OSError as error:
        raise StudioError(f"Port {port} is in use. Try: faceless studio --port {port + 1}") from error
    address = f"http://127.0.0.1:{port}"
    print(f"Studio is open at {address}\nEpisodes are saved in {studio.folder}\nPress Ctrl+C to stop.", flush=True)
    if open_browser:
        webbrowser.open(address)
    with studio:
        studio.serve_forever()
