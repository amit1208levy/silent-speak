"""Stand-ins for distutils helpers (distutils was removed in Python 3.12)."""

import re


def strtobool(val):
    val = str(val).lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return 1
    if val in ("n", "no", "f", "false", "off", "0"):
        return 0
    raise ValueError(f"invalid truth value {val!r}")


class LooseVersion:
    def __init__(self, v):
        self.parts = []
        for p in re.split(r"[.+]", str(v)):
            m = re.match(r"\d+", p)
            if m is None:
                break
            self.parts.append(int(m.group()))

    def __lt__(self, o):
        return self.parts < o.parts

    def __ge__(self, o):
        return self.parts >= o.parts

    def __gt__(self, o):
        return self.parts > o.parts

