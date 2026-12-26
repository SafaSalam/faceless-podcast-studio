# Faceless Podcast Studio

Turn a podcast recording into videos you can post, without showing your face.

You give it an audio file. It gives you:

- **A full-length video** (1920x1080) for YouTube, with your cover art, a moving waveform and captions that follow your voice
- **Short vertical clips** (1080x1920) for TikTok, Reels and Shorts, with large captions
- **Captions and a transcript** (`captions.srt`, `transcript.txt`)

It is free and runs on your own computer. Your recording is never uploaded. The internet is only needed to install it and to download the caption model once (about 480 MB).

## Install

You need [Python](https://www.python.org/downloads/) 3.10 or newer and [Git](https://git-scm.com/downloads).

```bash
git clone https://github.com/SafaSalam/faceless-podcast-studio.git
```

```bash
cd faceless-podcast-studio
```

```bash
python -m pip install .
```

On a Mac you may need to type `python3` instead of `python`.

## Use it

```bash
faceless studio
```

This opens a page in your browser. Drop in your recording, add a title and cover art, and press **Make videos**. Episodes are saved in the `Faceless Podcasts` folder in your home folder.

If the `faceless` command is not found, use `python -m faceless_studio.cli studio`.

### From the command line

```bash
faceless make episode.mp3 --title "Why your phone keeps winning" --show "The Quiet Hour" --cover cover.jpg
```

| Option | What it does |
| --- | --- |
| `--clips 5` | How many clips to pick (default 3) |
| `--clip 1:20-1:55` | Cut this exact clip instead; can be repeated |
| `--no-full` | Skip the full-length video |
| `--accent "#FF7A45"` | Highlight colour (default: taken from your cover) |
| `--model european` | For 25 European languages instead of English only |
| `--captions my.srt` | Use your own captions, in any language |
| `--fresh` | Redo the captions, discarding corrections |

## Good to know

- **Fix wrong words.** Correct them on the page, or edit `captions.srt` and run the same command again. Your corrections are kept.
- **Check the clips.** They are picked with simple rules, such as opening on a question and ending on a full sentence. The tool does not understand your topic, so use exact times when you know the best moment.
- **Other languages.** Languages outside the two models, such as Urdu, need captions you supply with `--captions`.
- **Speed.** A 10-minute episode took about 3 minutes on a 4-core machine.

## Development

```bash
python -m pip install -e ".[dev]"
```

```bash
pytest
```

## Credits

Speech recognition uses NVIDIA's Parakeet TDT models (CC BY 4.0) through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). The bundled [Inter](https://github.com/rsms/inter) font is under the SIL Open Font License.
