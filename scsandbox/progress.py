"""How far along a long job is, for the percentage shown while it runs.

A job names its steps and roughly how long each takes next to the others. Between two
steps the number keeps moving at the pace of the steps so far, and never past the end of
the step it's in, so it doesn't stand still during a long one or claim work that isn't done.
"""

from __future__ import annotations

import math
import time

# until the first steps show how fast this PC is
GUESS_SECONDS = 120.0


class Progress:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._steps: dict[str, tuple[float, float]] = {}   # name -> where it starts and ends
        self._from = self._at = self._end = self._seen = 0.0
        self._began = self._marked = clock()

    def plan(self, steps: dict[str, float], upto: float = 1.0) -> None:
        """The steps that come next, in order, with how long each takes next to the others.
        They share what is left up to `upto`."""
        at, total = self._seen, sum(steps.values()) or 1.0
        room = max(0.0, upto - at)
        self._steps, self._at = {}, at
        for name, weight in steps.items():
            self._steps[name] = (at, at + room * weight / total)
            at = self._steps[name][1]
        self._from = self._end = self._at
        self._began = self._marked = self._clock()

    def step(self, name: str, part: float = 0.0) -> None:
        """Now this far (0 to 1) into a step. A step that isn't planned is ignored."""
        if name not in self._steps:
            return
        start, end = self._steps[name]
        self._at, self._end = start + (end - start) * min(max(part, 0.0), 1.0), end
        self._marked = self._clock()

    @property
    def value(self) -> float:
        """0 to 1; never goes back."""
        left, done = self._end - self._at, self._at - self._from
        now = self._clock()
        if left > 0:
            pace = GUESS_SECONDS
            if done > 0.05:
                pace = max((self._marked - self._began) / done, 1.0)
            x = (now - self._marked) / (pace * left)
            if x > 0.8:       # slower than expected: close in on the step's end without reaching it
                x = 1 - 0.2 * math.exp(-(x - 0.8) / 0.2)
            self._seen = max(self._seen, self._at + left * x)
        self._seen = max(self._seen, self._at)
        return self._seen

    @property
    def percent(self) -> int:
        """For showing: 100 is left for when the job is done."""
        return min(99, int(100 * self.value))
