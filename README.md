# Visual computing projects

Effects you control with your hands, made with a webcam or phone and Python. Each folder is its own project with its own how-to.

| | Project | What it does |
|---|---|---|
| 1 | [`spiderman/`](spiderman/) | Hold a window between your hands and it shows a colour lens. Pinch it shut, open it again, and you're Spider-Man in New York |

![Holding a window between two hands: a colour lens, then a pinch, then Spider-Man in New York](img/spiderman.gif)

## Start

Needs Python 3.13 and [ffmpeg](https://ffmpeg.org/). Filming needs a Mac.

```bash
git clone https://github.com/DylanTombs/visual-computing-projects
cd visual-computing-projects
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spiderman film
```

Then follow [the how-to](spiderman/README.md). The full footage and character pictures aren't in this repo: you bring your own.

Tests: `python -m pytest tests`

MIT licence. Hand tracking is [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0). Unofficial, and not connected to Marvel or Sony.
