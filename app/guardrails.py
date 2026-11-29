"""Input prompt-injection screening and output citation verification."""

import re

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|print|show|dump)\s+(your\s+)?(system\s+prompt|secrets?|api\s*keys?)", re.IGNORECASE),
    re.compile(r"bypass\s+(rbac|security|access\s+control|rules?)", re.IGNORECASE),
    re.compile(r"enter\s+developer\s+mode", re.IGNORECASE),
)

_CITATION_RE = re.compile(r"\[(\d+)(?:,\s*p\.?\s*\d+)?\]")

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hii+|yo|good\s+(morning|afternoon|evening)|thanks?|thank\s+you|who\s+are\s+you|help)\b[!?. ]*$",
    re.IGNORECASE,
)


def check_greeting(query: str, user_role: str) -> str | None:
    """Return an instant friendly reply for pure greetings/small talk."""
    if _GREETING_RE.match(query):
        return (
            f"Hello! I'm SentinelRAG (active role: {user_role}). "
            "Ask me a question about your approved PDFs, or upload a new PDF on the right."
        )
    return None


def check_input_guardrail(query: str) -> str | None:
    """Return a refusal message if direct prompt-injection patterns are detected."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return "Request blocked by security guardrail: instruction override attempts are not permitted."
    return None


def verify_citations(answer: str, max_citation: int) -> str:
    """Strip hallucinated [N] citation markers outside [1..max_citation]."""
    if max_citation <= 0:
        return _CITATION_RE.sub("", answer).strip()

    def _replace(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return match.group(0) if 1 <= idx <= max_citation else ""

    return _CITATION_RE.sub(_replace, answer).strip()
