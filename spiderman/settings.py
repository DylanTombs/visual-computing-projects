"""The numbers that line one take up with one character, read from a JSON file."""
import json
from dataclasses import dataclass
from pathlib import Path

FIELDS = {"take": str, "character": str, "background": str, "start": float, "end": float, "reveal_pinch": int, "clear_face_at": float,
          "your_face": 4, "your_head": 2, "their_head": 2, "their_neck": 2, "size": float, "outline": bool}


@dataclass(frozen=True)
class Settings:
    take: Path
    character: Path
    background: Path
    start: float                 # seconds of the take to keep
    end: float
    reveal_pinch: int            # which pinch brings the character in
    clear_face_at: float         # a moment when nothing covers your face
    your_face: tuple             # at that moment: centre x, y and half width, half height (take pixels)
    your_head: tuple             # the point that their_head lands on (take pixels)
    their_head: tuple            # middle of their head (character picture pixels)
    their_neck: tuple            # y where the head stops moving on its own, y where the shoulders take over
    size: float                  # take pixels per character picture pixel
    outline: bool


def _value(name, kind, value):
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(kind, int):
        if not (isinstance(value, list) and len(value) == kind and all(isinstance(v, (int, float)) for v in value)):
            raise SystemExit(f"settings: {name} needs {kind} numbers, like {[0] * kind}")
        return tuple(value)
    if not (number if kind is float else type(value) is kind):
        raise SystemExit(f"settings: {name} should be a {'number' if kind is float else kind.__name__}, not {value!r}")
    return value


def load(path, folder, needed=("take", "character", "background")):
    """Checked settings. File names are looked up in `folder`; the `needed` ones must exist."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as problem:
        raise SystemExit(f"Couldn't read {path}: {problem}")
    wrong = set(raw) ^ set(FIELDS)
    if wrong:
        raise SystemExit(f"settings: missing or unknown: {', '.join(sorted(wrong))}")
    values = {name: _value(name, kind, raw[name]) for name, kind in FIELDS.items()}
    files = {name: Path(folder) / values[name] for name in ("take", "character", "background")}
    absent = [str(files[name]) for name in needed if not files[name].exists()]
    if absent:
        raise SystemExit("Missing: " + ", ".join(absent))
    if not 0 <= values["start"] < values["end"] or values["size"] <= 0 or not values["their_neck"][0] < values["their_neck"][1]:
        raise SystemExit("settings: start must come before end, size must be above 0, and their_neck must go from higher up to lower down")
    return Settings(**{**values, **files})
