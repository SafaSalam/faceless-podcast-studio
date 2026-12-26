import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from faceless_studio.web import Studio

SRT = "1\n00:00:00,000 --> 00:00:01,000\nHello\n"


@pytest.fixture
def studio(tmp_path):
    seen = []

    def maker(options, progress):
        seen.append(options)
        (options.out / "full.mp4").write_bytes(b"0123456789")
        if not (options.out / "captions.srt").exists():
            (options.out / "captions.srt").write_text(SRT)
        return {"clips": [], "audio": {"before": 9, "after": 7} if options.clean else None,
                "newer_notes": False, "lined_up": True}

    server = Studio(tmp_path / "episodes", 0, maker)
    server.seen = seen
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def call(studio, method, path, body=None, **headers):
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{studio.server_address[1]}{path}", data, headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def finished(studio, base):
    for _ in range(100):
        status = json.loads(call(studio, "GET", base)[1])
        if status["state"] in ("done", "failed"):
            return status
        time.sleep(0.02)
    raise AssertionError("never finished")


def begin(studio):
    base = "/episodes/" + json.loads(call(studio, "POST", "/episodes", {"title": "../../My Ep!"})[1])["id"]
    assert call(studio, "PUT", base + "/audio?name=../../x.mp3", b"sound")[0] == 200
    return base


def test_upload_make_fix_and_watch(studio, tmp_path):
    base = begin(studio)
    assert call(studio, "POST", base + "/make", {"clips": "2", "clip_times": "0:01-0:09, 1:00-1:20"})[0] == 200
    assert finished(studio, base)["full"]
    options = studio.seen[0]
    assert options.audio == tmp_path / "episodes" / "my-ep" / "audio.mp3" and options.audio.read_bytes() == b"sound"
    assert options.clips == 2 and options.clip_times == ["0:01-0:09", "1:00-1:20"]
    assert call(studio, "GET", base + "/files/full.mp4", Range="bytes=2-4") == (206, b"234")
    assert call(studio, "POST", base + "/make", {"captions": SRT.replace("Hello", "Hi")})[0] == 200
    finished(studio, base)
    assert b"Hi" in call(studio, "GET", base + "/files/captions.srt")[1]


def test_broken_captions_do_not_replace_good_ones(studio):
    base = begin(studio)
    call(studio, "POST", base + "/make", {})
    finished(studio, base)
    assert call(studio, "POST", base + "/make", {"captions": "oops"})[0] == 400
    assert b"Hello" in call(studio, "GET", base + "/files/captions.srt")[1]


def test_other_sites_and_other_files_are_refused(studio):
    base = begin(studio)
    assert call(studio, "GET", base, Origin="https://evil.example")[0] == 403
    assert call(studio, "GET", "/", Host="evil.example")[0] == 403
    assert call(studio, "GET", base + "/files/audio.mp3")[0] == 404
    assert call(studio, "GET", base + "/files/..%2F..%2Fsecret.txt")[0] == 404
    assert call(studio, "GET", "/")[0] == 200


def test_make_needs_a_recording(studio):
    base = "/episodes/" + json.loads(call(studio, "POST", "/episodes", {})[1])["id"]
    assert call(studio, "POST", base + "/make", {})[0] == 400


def test_cleaning_and_music_reach_the_maker(studio):
    base = begin(studio)
    assert call(studio, "PUT", base + "/intro?name=theme.mp3", b"tune")[0] == 200
    call(studio, "POST", base + "/make", {"clean": True})
    assert finished(studio, base)["audio"] == {"before": 9, "after": 7}
    assert studio.seen[0].clean and studio.seen[0].intro.name == "intro.mp3" and studio.seen[0].outro is None
    call(studio, "POST", base + "/make", {"clean": False})
    assert finished(studio, base)["audio"] is None
    assert not studio.seen[1].clean and studio.seen[1].intro is None
    call(studio, "POST", base + "/make", {"clean": True, "without": ["intro"]})
    finished(studio, base)
    assert studio.seen[2].clean and studio.seen[2].intro is None


def test_notes_can_be_edited_on_the_page(studio):
    base = begin(studio)
    assert call(studio, "PUT", base + "/notes", {"text": "My notes \u06c1"})[0] == 200
    assert call(studio, "GET", base + "/files/show-notes.txt")[1].decode() == "My notes \u06c1"


def test_guest_details_reach_the_maker(studio):
    base = begin(studio)
    assert call(studio, "PUT", base + "/guest?name=ali.m4a", b"voice")[0] == 200
    call(studio, "POST", base + "/make", {"speakers": "Sana, Ali", "guest_delay": "2.5"})
    assert finished(studio, base)["lined_up"] is True
    options = studio.seen[0]
    assert options.guests[0].name == "guest.m4a" and options.guest_delays == [2.5] and len(options.speakers) == 2
    call(studio, "POST", base + "/make", {"without": ["guest"]})
    finished(studio, base)
    assert studio.seen[1].guests == [] and studio.seen[1].guest_delays == []
    assert call(studio, "POST", base + "/make", {"guest_delay": "soon"})[0] == 400
