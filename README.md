# Faceless Podcast Studio

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-007808?logo=ffmpeg&logoColor=white)

Turn a podcast recording into videos you can post, without showing your face.

You give it an audio file. It gives you:

- **A full-length video** (1920x1080) for YouTube, with your cover art, a moving waveform and captions that follow your voice
- **Short vertical clips** (1080x1920) for TikTok, Reels and Shorts, with large captions
- **A cleaned-up audio file** (`episode.mp3`) for Spotify and Apple Podcasts, with background noise and long pauses removed, even volume, and your intro and outro music
- **Show notes** (`show-notes.txt`): title ideas, a description, chapters and hashtags to edit and paste into YouTube or Spotify
- **Captions and a transcript** (`captions.srt`, `transcript.txt`)

It is free and runs on your own computer. Your recording is never uploaded. The internet is only needed to install it and to download the speech models once (about 550 MB).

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

![The studio page: choose a recording, add a title and cover art, then make the videos](docs/screenshots/studio.png)

If the `faceless` command is not found, use `python -m faceless_studio.cli studio`.

### From the command line

```bash
faceless make episode.mp3 --title "Why your phone keeps winning" --show "The Quiet Hour" --cover cover.jpg
```

With a guest, on one recording or with a file from each person:

```bash
faceless make episode.mp3 --speakers "Sana, Ali" --clean
```

```bash
faceless make sana.m4a --guest ali.m4a --speakers "Sana, Ali"
```

To only clean up the audio, without making videos:

```bash
faceless clean episode.mp3 --intro theme.mp3 --outro theme.mp3
```

For the show notes and captions without any videos, add `--clips 0 --no-full`.

| Option | What it does |
| --- | --- |
| `--clean` | Clean up the sound before making the videos |
| `--intro theme.mp3` | Open with music, which fades under your voice (also turns on cleaning) |
| `--outro theme.mp3` | Close with music (also turns on cleaning) |
| `--speakers "Sana, Ali"` | Name the speakers in the captions, in the order they first speak |
| `--guest ali.m4a` | A guest's own recording of the same conversation; can be repeated (also turns on cleaning) |
| `--guest-delay 2.5` | Seconds after yours that the guest's recording began, if lining up by sound fails |
| `--clips 5` | How many clips to pick (default 3) |
| `--clip 1:20-1:55` | Cut this exact clip instead, using times in the finished episode; can be repeated |
| `--no-full` | Skip the full-length video |
| `--accent "#FF7A45"` | Highlight colour (default: taken from your cover) |
| `--model european` | For 25 European languages instead of English only |
| `--captions my.srt` | Use your own captions, in any language |
| `--fresh` | Redo the captions, discarding corrections |

## Good to know

- **Fix wrong words.** Correct them on the page, or edit `captions.srt` and run the same command again. Your corrections are kept.
- **Listen before you publish.** Cleaning works best on steady noise such as fans, traffic and hum. It treats music in the recording as noise, so add music with `--intro` and `--outro` instead.
- **Use music you have the rights to.** Platforms can mute or remove episodes with copyrighted songs.
- **Show notes are a rough draft.** They are picked from your own words with simple rules, in English only. Saying "now let's talk about..." when you change topic gives much better chapters. Episodes under two minutes get no chapters.
- **For better writing,** paste `ai-prompt.txt` into Claude or any AI chat. It works in other languages too. It contains your whole transcript, so pasting it shares your words with that service.
- **Your edits are safe.** Edited show notes are never overwritten; a newer draft goes to `show-notes-new.txt`.
- **Recording a guest.** One recording each gives the best result, because the tool then knows exactly who is speaking. With a single recording it recognises voices, and can mix people up when they talk over each other or swap quickly.
- **Lining up two recordings.** Phones in the same room are matched by sound. Headset recordings from a call share no sound, so they are assumed to start together; use `--guest-delay` if they did not.
- **Wrong name on a line?** In the captions, `Ali:` marks who speaks from there on. Add or change names there and make the videos again. If all the names are swapped, swap them in `--speakers`.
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

Noise removal uses the [DPDFNet](https://github.com/ceva-ip/DPDFNet) model, speakers are recognised with pyannote segmentation and 3D-Speaker models, and speech recognition uses NVIDIA's Parakeet TDT models (CC BY 4.0), all through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). The bundled [Inter](https://github.com/rsms/inter) font is under the SIL Open Font License.
