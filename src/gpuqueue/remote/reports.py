"""Run reports: a session marks jobs with `submit --report TITLE`, and writes one report
when all of them have ended."""
import hashlib

TITLE_MAX = 80


def report_id(session_id: str, title: str) -> str:
    return hashlib.sha256((session_id.lower() + "\n" + title).encode("utf-8")).hexdigest()[:12]


def check_title(title: str) -> str | None:
    """None when the title is valid, otherwise the reason."""
    if not title.strip():
        return "report title is empty"
    if len(title) > TITLE_MAX:
        return f"report title is longer than {TITLE_MAX} characters"
    if not title.isprintable():
        return "report title has a newline, tab or other unprintable character"
    return None
