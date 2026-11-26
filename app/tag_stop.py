"""Stop a streamed text reply at a configured closing tag."""

import re
from typing import Any, Optional


_TAG_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.:\-]{0,63}")


class TagStop:
    def __init__(self, tag: str, count: int, exempt: str = ""):
        self.tag = tag
        self.count = count
        self._exempt = exempt
        self._target_depth = 0
        self._exempt_depth = 0
        self._completed = 0
        self._pending = ""
        names = [tag, exempt] if exempt else [tag]
        self._markers = tuple(f"<{prefix}{name}>" for name in names for prefix in ("", "/"))
        self._pattern = re.compile(r"<(/?)(" + "|".join(map(re.escape, names)) + r")>")
        self._tail_length = max(map(len, self._markers)) - 1

    @classmethod
    def from_settings(cls, settings: dict[str, Any]) -> Optional["TagStop"]:
        tag = settings.get("tag_stop_name")
        exempt = settings.get("tag_stop_exempt", "")
        count = settings.get("tag_stop_count", 1)
        if not isinstance(tag, str) or not _TAG_NAME.fullmatch(tag):
            return None
        if not isinstance(exempt, str) or (exempt and (exempt == tag or not _TAG_NAME.fullmatch(exempt))):
            return None
        if type(count) is not int or not 1 <= count <= 999:
            return None
        return cls(tag, count, exempt)

    def cutoff(self, content: str) -> Optional[int]:
        """Return the length of the new content to keep when a complete tag matches."""
        text = self._pending + content
        for match in self._pattern.finditer(text):
            closing, name = match.groups()
            if name == self._exempt:
                self._exempt_depth = max(0, self._exempt_depth + (-1 if closing else 1))
            elif not self._exempt_depth:
                if not closing:
                    self._target_depth += 1
                elif self._target_depth:
                    self._target_depth -= 1
                    if not self._target_depth:
                        self._completed += 1
                        if self._completed == self.count:
                            return match.end() - len(self._pending)
        tail = text[-self._tail_length:]
        start = tail.rfind("<")
        suffix = tail[start:] if start != -1 else ""
        self._pending = suffix if any(marker.startswith(suffix) and marker != suffix
                                      for marker in self._markers) else ""
        return None
