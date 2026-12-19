"""Where a sound's rows go in the prompt, so that the model knows when something was said.

A sound's rows carry no time: in one unbroken run, the model hears every word and cannot say when it fell. The ear hears the
sound whole; here its rows are cut into pieces of about a second, and each piece stands beside the time it belongs to:

- woven (`"weave": true` on a sound right after a video): each piece follows the video frames of the same moment.
- marked (`"marks": 1` on a sound of its own): each piece follows its time, written as a video's frames have theirs."""
from __future__ import annotations

EVERY_S = 1.0
SECONDS_MAX = 60.0


def seconds_of(value, what: str) -> float:
    """An option that says how long a piece is: true for the default, or the seconds."""
    if value is True:
        return EVERY_S
    if not isinstance(value, (int, float)) or not 0.2 <= value <= SECONDS_MAX:
        raise ValueError(f"a sound's {what} must be true or a number of seconds from 0.2 to {SECONDS_MAX:.0f}, not {value!r}")
    return float(value)


def check(item: dict, before: dict | None, seconds: bool) -> None:
    """Refuse a sound item's options it cannot have. `before`: the item right before it in its message; `seconds`: its
    length is known (a live stream's is not)."""
    start = item.get("start")
    if start is not None and (isinstance(start, bool) or not isinstance(start, (int, float)) or not 0 <= start < 1e7):
        raise ValueError(f"a sound's start must be a number of seconds from 0, not {start!r}")
    if not item.get("weave") and not item.get("marks"):
        return
    if not seconds:
        raise ValueError("a live stream takes no weave or marks")
    if item.get("weave") and item.get("marks"):
        raise ValueError("a sound takes weave or marks, not both")
    seconds_of(item.get("weave") or item.get("marks"), "weave" if item.get("weave") else "marks")
    if item.get("weave") and (before is None or before.get("type") != "video"):
        raise ValueError("a sound with weave must come right after its video")


class Pieces:
    """A sound of `rows` rows and `seconds` seconds, cut at times."""

    def __init__(self, rows: int, seconds: float):
        self.rows, self.seconds, self.at, self.counts = rows, max(seconds, 1e-3), 0, []

    def to(self, t: float, last: bool = False) -> bool:
        """The rows from the last cut to second `t` as the next piece; False when there is none."""
        end = self.rows if last else min(self.rows, round(self.rows * t / self.seconds))
        if end <= self.at:
            return False
        self.counts.append(end - self.at)
        self.at = end
        return True


def marked(rows: int, seconds: float, every: float, start: float) -> list[tuple[str, int]]:
    """A sound of its own as (its time as text, its rows) pieces."""
    pieces, out = Pieces(rows, seconds), []
    n = max(1, round(seconds / every))
    for k in range(n):
        if pieces.to((k + 1) * seconds / n, last=k == n - 1):
            out.append((f"<{start + k * seconds / n:.1f} seconds>", pieces.counts[-1]))
    return out


def woven(times: list[float], rows: int, seconds: float, every: float, start: float, run: str) -> tuple[list[str], list[int]]:
    """(the text after each of the video's frame groups, the rows of each piece in order) for the sound of a video whose
    groups are at `times` (seconds of the clip). `run`: the text of one piece, its pad written once. Groups closer together
    than `every` share a piece, and a longer gap holds several, each with its time."""
    pieces, after, since = Pieces(rows, seconds), [], 0.0
    for i, t in enumerate(times):
        last = i == len(times) - 1
        end = max(seconds, t) if last else (t + times[i + 1]) / 2
        if not last and end - since < 0.75 * every:
            after.append("")
            continue
        n = max(1, round((end - since) / every))
        text = ""
        for k in range(n):
            at = since + k * (end - since) / n
            if pieces.to(since + (k + 1) * (end - since) / n, last=last and k == n - 1):
                text += (f"<{start + at:.1f} seconds>" if n > 1 else "") + run
        after.append(text)
        since = end
    return after, pieces.counts
