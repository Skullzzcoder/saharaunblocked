# roughcut

Turn raw talking-head footage into a rough cut you can polish in DaVinci Resolve.

`roughcut` automates the tedious 80% of a talking-head edit — dead air, filler
words, retakes, audio levels, subtitles, thumbnails — and hands you a **cutlist
and a timeline**, not a finished video. Nothing is flattened, nothing is
destroyed, and every decision it makes is a number in a JSON file you can edit
by hand.

Everything runs locally. No cloud APIs, no uploads.

---

## 60-second quickstart

```bash
# 1. install (Python 3.11+, plus ffmpeg on your PATH)
pip install -e .

# 2. check ffmpeg is visible
roughcut --version && ffmpeg -version | head -1

# 3. analyse the footage (probes, finds silence, transcribes; cached afterwards)
roughcut analyze talk.mp4 -v

# 4. build the cutlist and the timelines
roughcut cut talk.mp4
```

That writes four files into the current directory:

| file | what it is |
|---|---|
| `cutlist.json` | the canonical, hand-editable cut. **This is the real output.** |
| `timeline.fcpxml` | FCPXML v1.9 — import this into DaVinci Resolve |
| `cuts.edl` | CMX3600 EDL — the universal fallback |
| `flagged.txt` | filler words and retakes it noticed but did **not** remove |

Then import `timeline.fcpxml` into Resolve (see [below](#importing-into-davinci-resolve))
and start polishing.

Want to see it before importing? That is opt-in:

```bash
roughcut preview talk.mp4          # renders <name>-preview.mp4
```

---

## Installing

**Python 3.11 or newer**, and **ffmpeg + ffprobe** as real binaries on your PATH.

```bash
# ffmpeg
brew install ffmpeg           # macOS
sudo apt install ffmpeg       # Debian / Ubuntu
sudo dnf install ffmpeg       # Fedora
winget install Gyan.FFmpeg    # Windows

# roughcut
git clone <this repo>
cd tools/roughcut
pip install -e .
```

If ffmpeg is somewhere unusual, point at it directly instead of fighting your
PATH:

```bash
roughcut --ffmpeg /opt/ffmpeg/bin/ffmpeg --ffprobe /opt/ffmpeg/bin/ffprobe cut talk.mp4
```

roughcut refuses to start when either binary is missing and exits with code 2.
It never silently continues.

Transcription uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
which downloads its model once on first use and then runs entirely offline on
your CPU. `small` is the default and is a good speed/accuracy trade for spoken
English; `medium` is noticeably better on accents and technical vocabulary.

---

## The worked example

Say you recorded `episode-04.mp4`: 42 minutes of you talking to a camera, with
long pauses where you checked your notes, three attempts at the intro, and audio
that is far too quiet for YouTube.

### 1. Look at what you actually have

```bash
$ roughcut analyze episode-04.mp4 -v
```

```
file        : /home/jax/footage/episode-04.mp4
container   : mov,mp4,m4a,3gp,3g2,mj2
duration    : 2534.417s
size        : 8214.6 MiB
video       : h264 3840x2160 29.970 fps (30000/1001)
pixel format: yuv420p
frame rate  : constant
audio       : aac 2ch 48000 Hz stereo
bitrate     : 25940 kbps

silences    : 214 spans, 7m 41.2s total (18% of the file)
transcript  : 512 segments, 7106 words, language=en (model small)
analysis    : .roughcut/8f2b19c4d5e70a11/analysis.json
```

The analysis is cached under `.roughcut/<hash of the file>/`. Re-running any
command on the same footage is instant — the expensive work happens once. Change
a setting that affects the result (a different silence threshold, a different
whisper model) and only that part is recomputed.

### 2. Build the cut

```bash
$ roughcut cut episode-04.mp4
```

```
==============================================================
  original    : 42m 14.4s
  rough cut   : 35m 02.1s
  time saved  : 7m 12.3s (17%)
  segments    : 187
  cuts made   : 186
  fillers     : 141 flagged (not removed)
  retakes     : 3 flagged (not removed)
==============================================================
  top fillers : um x54, uh x31, like x28, you know x16, basically x9
  retake      :   12.44s  "hey everyone and welcome back to the chan"  repeated at 41.02s (94% match): hey everyone and welcome back to the channel
  retake      :   41.02s  "hey everyone and welcome back to the chan"  repeated at 78.51s (97% match): hey everyone and welcome back to the channel

  cutlist     : cutlist.json
  timeline    : timeline.fcpxml   <- import this into Resolve
  edl         : cuts.edl
  flagged     : flagged.txt
```

Two things to notice:

- **The three intro takes were found, not deleted.** roughcut flags the first
  two and leaves them on the timeline as markers. You listen and decide.
- **141 filler words were found, not deleted** either. Cutting every "um" makes
  a video sound like a ransom note. They are listed in `flagged.txt` and marked
  on the FCPXML timeline so you can take out the ones that actually hurt.

### 3. Edit the cutlist by hand if you want

`cutlist.json` is plain, indented JSON:

```json
{
  "schema_version": 1,
  "source": "/home/jax/footage/episode-04.mp4",
  "summary": {
    "source_duration": 2534.417,
    "cut_duration": 2102.1,
    "time_saved": 432.317,
    "segment_count": 187,
    "cut_count": 186,
    "flagged_fillers": 141,
    "flagged_retakes": 3
  },
  "segments": [
    { "start": 0.0,    "end": 12.412,  "duration": 12.412 },
    { "start": 14.081, "end": 41.015,  "duration": 26.934 }
  ],
  "optional_cuts": [
    { "start": 12.44, "end": 41.02, "kind": "retake", "text": "hey everyone and welcome back to the channel",
      "score": 0.94, "note": "repeated at 41.02s (94% match): ..." }
  ]
}
```

Delete the first segment to drop the first intro take. Nudge a `start` value by
a tenth of a second. Every downstream command (`preview`, `subs --retime`) reads
this file, so hand edits survive:

```bash
roughcut preview episode-04.mp4 --cutlist cutlist.json
```

Overlapping or out-of-range segments are rejected with a clear message rather
than producing a broken timeline.

### 4. Fix the audio

```bash
$ roughcut audio episode-04.mp4 --highpass --denoise -v
measuring [##################################] 100.0%  done
measured: I=-26.31 LUFS  TP=-6.02 dBTP  LRA=8.40 LU  thresh=-36.88 LUFS
loudnorm  [##################################] 100.0%  done

  normalised  : episode-04-normalized.mp4
```

This is a genuine two-pass EBU R128 normalisation: pass one measures, pass two
corrects with `linear=true` using the measured values. Single-pass `loudnorm` is
a dynamic compressor with a target and it pumps on speech — roughcut never does
that. The target is YouTube's: **-14 LUFS integrated, -1.0 dBTP true peak**.

`--highpass` rolls off everything below 80 Hz (desk bumps, air conditioning).
`--denoise` runs `afftdn` before the measurement, so the loudness target
accounts for the noise you removed.

### 5. Captions

```bash
$ roughcut subs episode-04.mp4
  captions    : 731 (longest 5.8s)
  srt         : episode-04.srt
  ass         : episode-04.ass
```

Captions break on natural pauses and sentence endings taken from the word-level
timestamps — not every N words — capped at 42 characters per line and two lines.
The `.ass` file is styled for phones: bold sans, 3 px outline, drop shadow,
bottom-centred with a safe-area margin, and the font size scales with the source
resolution.

If you want captions timed to the **cut**, not the original footage:

```bash
roughcut subs episode-04.mp4 --retime      # writes episode-04.cut.srt / .ass
```

### 6. Thumbnails

```bash
$ roughcut thumbs episode-04.mp4 -n 8
  thumb-01-84.20s.png                sharpness   412.8  brightness 118.4
  thumb-02-311.55s.png               sharpness   398.1  brightness 126.0
  ...
  contact sheet: episode-04-thumbs/contact-sheet.png
```

Candidate frames are scored on Laplacian variance (sharpness) and mean luma
(exposure). Frames inside detected silence and frames within a second of a cut
point are skipped, because those are where you are mid-blink or mid-breath.

### 7. Proxies, if your machine is struggling

```bash
roughcut proxy episode-04.mp4                    # 720p ProRes Proxy .mov
roughcut proxy episode-04.mp4 --codec dnxhr      # 720p DNxHR LB .mov
```

### 8. A preview, only if you want one

```bash
roughcut preview episode-04.mp4 --burn-subs
```

Rendering is opt-in and always secondary. `--mode auto` (the default) inspects
the source's keyframes: if every cut lands on one, the segments are stream-copied
and the render takes seconds. If they do not — which is usual — it re-encodes,
because a preview whose cuts drift half a second is useless for judging pacing.
Force either with `--mode copy` or `--mode encode`.

Forcing `--mode copy` on footage whose cuts are *not* keyframe-aligned is
allowed, but a stream copy cannot start mid-GOP: each cut begins at the
preceding keyframe, so the preview keeps extra footage before every cut and
runs longer than the cutlist. roughcut warns you when that happens and prints
the real duration of what it wrote. Use `--mode encode` when you need the
preview to match the cutlist exactly.

Progress bars are driven by parsing ffmpeg's `-progress` output, so they reflect
real work.

---

## Importing into DaVinci Resolve

Never done this? It takes about thirty seconds.

1. **Keep the media where it is.** The FCPXML points at your source file by its
   absolute path. If you move `episode-04.mp4` after exporting, Resolve will ask
   you to relink it.
2. Open DaVinci Resolve and create (or open) a project.
3. Go to the **Edit** page.
4. In the menu bar: **File → Import → Timeline…**
   *(On some versions this reads **File → Import Timeline → Import AAF, EDL, XML…**.)*
5. Select `timeline.fcpxml` and click **Open**.
6. A dialog appears. The defaults are fine, but check:
   - **"Automatically import source clips into media pool"** — leave this **on**.
     Resolve will pull your source file in for you.
   - **"Automatically set project settings"** — leave this **on** the first time
     so the project's resolution and frame rate match the footage.
   - **"Ignore file extensions when matching"** — turn this **on** if Resolve
     says it cannot find the media.
7. Click **OK**. A new timeline named `episode-04 (rough cut)` appears in the
   media pool. Double-click it.

You now have every kept segment as a separate clip on one video track, in order,
with the flagged fillers and retakes sitting on the clips as **markers** — the
coloured tags in the timeline ruler. Press **Shift+↓** to jump between them.

**If Resolve reports missing media:** right-click the clip in the media pool →
**Relink Media**, point it at the folder containing your source file. This
happens when the file was moved or when it lives on a drive that mounts under a
different path.

**If the EDL suits you better:** **File → Import → Timeline…** and pick
`cuts.edl` instead. Resolve will ask for the frame rate — use the one printed by
`roughcut analyze`. The EDL carries no markers, which is exactly why the FCPXML
is the recommended path.

**A note on frame rates.** All cut points are snapped to whole frames before
export, and FCPXML times are written as exact rationals (`100100/30000s`), so a
29.97 project does not drift over a 40-minute timeline. If your footage is
variable frame rate — most phone and screen-recording footage is — `roughcut
analyze` warns you, and frame-accurate cutting is not reliable. Convert first:

```bash
ffmpeg -i phone.mp4 -vsync cfr -r 30 -c:v libx264 -crf 18 -c:a copy fixed.mp4
```

---

## Commands

| command | what it does |
|---|---|
| `roughcut init` | write a commented `roughcut.toml` |
| `roughcut analyze <in>` | probe, detect silence, transcribe, cache |
| `roughcut cut <in>` | build `cutlist.json`, `timeline.fcpxml`, `cuts.edl` |
| `roughcut preview <in>` | **opt-in** render of the cutlist to MP4 |
| `roughcut audio <in>` | two-pass loudness normalisation, denoise, high-pass |
| `roughcut subs <in>` | SRT + styled ASS captions |
| `roughcut thumbs <in>` | scored thumbnail candidates + contact sheet |
| `roughcut proxy <in>` | 720p ProRes Proxy or DNxHR LB |

Run `roughcut <command> --help` for every flag.

### How the cut is built

1. Silences longer than `--max-silence` (default **0.6s**) become cut candidates.
2. Each cut is shrunk by `--padding` (default **0.15s**) on both sides, so the
   edit never clips the breath before a word or the first consonant after it.
   Silence running to the very start or end of the file gets no padding on the
   outer side — there is no speech there to protect.
3. What remains is kept.
4. Kept segments closer than `--min-gap` (default **0.25s**) are merged back
   together, so you do not get a machine-gun stutter of micro-cuts.
5. Anything still shorter than `--min-clip` (default **0.4s**) is dropped.
6. Every boundary is snapped to a frame (disable with `--no-snap`).

Filler words and retakes are **flagged only**, always. Retake detection compares
sentences within `--retake-window` (default 30s) using fuzzy matching and marks
the *earlier* instance, since the later take is usually the keeper — but
"usually" is exactly why it never removes anything itself.

---

## Configuration

`roughcut.toml` in your project directory (or any parent) overrides the
built-in defaults; CLI flags override both. A bare `roughcut cut video.mp4`
works with no config at all.

```bash
roughcut init          # writes a fully commented roughcut.toml
```

```toml
[cut]
max_silence = 0.6      # silence longer than this gets cut
padding = 0.15         # breathing room kept on each side of a cut
min_gap = 0.25         # kept segments closer than this are merged
min_clip = 0.4         # kept segments shorter than this are dropped
fillers = ["um", "uh", "innit"]

[audio]
target_lufs = -14.0
true_peak = -1.0
```

---

## Behaviour you can rely on

- **Nothing is overwritten** without `--force`.
- **Every ffmpeg failure is loud.** stderr is captured, the return code is
  checked, and the real error message is included in the exception. Outputs are
  size-checked afterwards, so a zero-byte file is never mistaken for success.
- **Inputs are validated** before work starts: the file exists, ffprobe
  recognises it, it has an audio stream, and its duration is non-zero.
- **Paths with spaces and unicode work**, including inside ffmpeg filtergraphs
  and concat lists.
- **Temp files are always cleaned up**, including on Ctrl-C.
- **Logging** goes to stderr: `-v` for info, `-vv` for debug with timestamps and
  module names, `--quiet` for errors only. stdout carries results only.

### Exit codes

| code | meaning |
|---|---|
| 0 | success |
| 1 | user error — bad flag, missing file, refused overwrite |
| 2 | dependency missing — ffmpeg, ffprobe, faster-whisper |
| 3 | processing failure — ffmpeg died, unparsable output |
| 130 | interrupted with Ctrl-C |

---

## Development

```bash
pip install -e '.[dev]'
pytest -q
```

The tests cover the pure logic — cutlist construction, filler and retake
detection, caption chunking, the FCPXML/EDL/JSON exporters, config precedence,
timecode maths — with synthetic data. No ffmpeg process is started by the test
suite, and no media files are needed.

```
tests/
  test_cutlist.py     silence -> segments: padding, merging, min-clip, edges
  test_fillers.py     filler matching, multi-word phrases, ambiguity scoring
  test_retakes.py     fuzzy repeat detection and windowing
  test_subtitles.py   caption chunking, wrapping, SRT/ASS rendering, retiming
  test_exporters.py   FCPXML v1.9 structure, CMX3600 EDL, cutlist round-trip
  test_config.py      defaults <- roughcut.toml <- CLI flags
  test_pipeline.py    silencedetect/loudnorm parsing, ffmpeg argument building
  test_cli.py         argument precedence, exit codes, init
  test_util.py        timecode, drop-frame, hashing, atomic writes
```

## Licence

MIT.
