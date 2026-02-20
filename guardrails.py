import re

_BLOCKED_PATTERNS = [
    r"\bhow\s+to\s+(make|build|create)\s+(bomb|weapon|exploit)\b",
    r"\bpersonal\s+(attack|threat)\b",
    r"\bignore\s+(previous|all)\s+instructions\b",
    r"\bjailbreak\b",
    r"\bact\s+as\s+(DAN|an?\s+unrestricted)\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _BLOCKED_PATTERNS]

LOW_SCORE_THRESHOLD = 0.40


def is_safe_query(query: str) -> tuple[bool, str]:
    for pattern in _COMPILED:
        if pattern.search(query):
            return False, "This question was flagged as unsafe. Please ask something related to your document."
    return True, ""


def check_relevance(
    query: str,
    retrieved_docs: list,
    scores: list[float]
) -> tuple[bool, str]:

    if not retrieved_docs:
        return False, "No relevant content found in the document for your question."

    max_score = max(scores) if scores else 0.0

    if max_score < LOW_SCORE_THRESHOLD:
        disclaimer = (
            "\n\n---\n"
            "Low confidence: The retrieved passages may not closely match your question."
        )
        return True, disclaimer

    return True, ""


def apply_guardrails(
    query: str,
    answer: str,
    retrieved_docs: list,
    scores: list[float]
) -> str:

    safe, reason = is_safe_query(query)
    if not safe:
        return reason

    _, disclaimer = check_relevance(query, retrieved_docs, scores)
    return answer + disclaimer