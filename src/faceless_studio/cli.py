"""The `faceless` command."""

import argparse
import sys
from pathlib import Path

from . import StudioError
from .clean import clean
from .pipeline import Options, make
from .transcribe import MODELS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="faceless", description="Turn a podcast recording into faceless videos.")
    commands = parser.add_subparsers(dest="command", required=True)

    page = commands.add_parser("studio", help="open the drag-and-drop page in your browser")
    page.add_argument("--port", type=int, default=8765)
    page.add_argument("--folder", type=Path, default=Path.home() / "Faceless Podcasts", help="where episodes are saved")
    page.add_argument("--no-browser", action="store_true", help="only print the address")

    tidy = commands.add_parser("clean", help="only clean up a recording, without making videos")
    run = commands.add_parser("make", help="make videos from a recording")
    for command in (tidy, run):
        command.add_argument("audio", type=Path, help="your recording (mp3, m4a, wav, ...)")
        command.add_argument("--title", default="", help="episode title")
        command.add_argument("--show", default="", help="podcast name")
        command.add_argument("--intro", type=Path, metavar="MUSIC", help="music to open with")
        command.add_argument("--outro", type=Path, metavar="MUSIC", help="music to close with")
        command.add_argument("--out", type=Path, help="output folder (default: <recording>-videos)")
        command.add_argument("--guest", action="append", default=[], type=Path, metavar="AUDIO",
                             help="a guest's own recording of the same conversation; repeat for more guests")
        command.add_argument("--guest-delay", action="append", default=[], type=float, metavar="SECONDS",
                             help="how long after yours the guest's recording began, if lining up by sound fails")
    run.add_argument("--speakers", default="", metavar='"Sana, Ali"',
                     help="names in the order they first speak; with --guest, yours first and then each guest's")
    run.add_argument("--clean", action="store_true",
                     help="remove noise and long pauses and even out the volume (always on with music)")
    run.add_argument("--cover", type=Path, help="cover art (jpg or png)")
    run.add_argument("--accent", help="highlight colour like #FF7A45 (default: taken from the cover)")
    run.add_argument("--clips", type=int, default=3, help="how many clips to pick (default 3, 0 for none)")
    run.add_argument("--clip", action="append", default=[], metavar="1:20-1:55", help="cut this exact clip; repeatable")
    run.add_argument("--no-full", action="store_true", help="skip the full-length video")
    run.add_argument("--captions", type=Path, metavar="FILE.srt", help="use these captions, in any language")
    run.add_argument("--model", choices=MODELS, default="english", help="speech model (european covers 25 languages)")
    run.add_argument("--fresh", action="store_true", help="redo the captions, discarding corrections")
    return parser


def show_progress(stage: str, fraction: float) -> None:
    if sys.stderr.isatty():
        print(f"\r\033[K{stage}  {fraction:.0%}", end="", file=sys.stderr, flush=True)
    elif stage != show_progress.stage:
        print(stage, file=sys.stderr, flush=True)
    show_progress.stage = stage


show_progress.stage = ""


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02}"


NOT_LINED_UP = ("The recordings shared no sound to match, so they were started together. "
                "If people answer too early or late, set --guest-delay.")


def shortened(before: float, after: float) -> str:
    return f"Trimming long pauses took the recording from {clock(before)} to {clock(after)}."


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "studio":
            from .web import serve

            serve(args.folder, args.port, not args.no_browser)
            return 0
        out = args.out or args.audio.with_name(args.audio.stem + "-videos")
        if args.command == "clean":
            done = clean(args.audio, out, args.intro, args.outro, args.title, args.show, show_progress,
                         args.guest, args.guest_delay)
            print(f"\nDone. Your episode is {done.audio}", file=sys.stderr)
            if not done.lined_up:
                print(NOT_LINED_UP, file=sys.stderr)
            print(shortened(done.before, done.after), file=sys.stderr)
            return 0
        result = make(Options(args.audio, out, args.title, args.show, args.cover, args.accent, args.clips, args.clip,
                              not args.no_full, args.captions, args.model, args.fresh,
                              args.clean, args.intro, args.outro, args.speakers.split(","), args.guest, args.guest_delay), show_progress)
    except StudioError as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    print(f"\nDone. Your files are in {out}", file=sys.stderr)
    if result["audio"]:
        print(f"  episode.mp3 is ready for podcast apps. {shortened(**result['audio'])}", file=sys.stderr)
    print("  show-notes.txt has a draft description and chapters. For a better version, paste ai-prompt.txt into an AI chat.",
          file=sys.stderr)
    if not result["lined_up"]:
        print("  " + NOT_LINED_UP, file=sys.stderr)
    if result["newer_notes"]:
        print("  Your edited show notes were kept. A new draft is in show-notes-new.txt.", file=sys.stderr)
    for number, clip in enumerate(result["clips"], 1):
        print(f"  clip-{number}.mp4  {clock(clip['start'])}-{clock(clip['end'])}  {clip['text']}")
    print(f"\nWrong word? Fix it in {out / 'captions.srt'} and run the same command again.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
