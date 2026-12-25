"""Split dense dictated prose into paragraphs of similar length."""

import re


_BOUNDARY = re.compile(r"""(?<=[.!?])[ \t]+(?=[¿¡"“«(]?[A-ZÁÉÍÓÚÜÑ])""")
_ABBREVIATION = re.compile(r"\b(?:[A-ZÁÉÍÓÚÜÑ]|[Ss]ra?|[Dd]ra?|Mr|Mrs|Ms|St)\.$")
_TRANSITION = re.compile(
    r"(?:sin embargo|la diferencia|en cambio|por otr[oa] (?:lado|parte)|además|aparte|por último|"
    r"however|in contrast|on the other hand|besides|finally)\b",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"(?:[-*]|\d+[.)])\s")
_MIN_SPLIT_WORDS = 100
_TARGET_WORDS = 80
_MIN_PARAGRAPH_WORDS = 30
_SHORT_PARAGRAPH_COST = 5.0
_TRANSITION_BONUS = 0.15


def _sentences(text: str) -> list[str]:
    sentences = []
    start = 0
    for boundary in _BOUNDARY.finditer(text):
        if not _ABBREVIATION.search(text, max(0, boundary.start() - 6), boundary.start()):
            sentences.append(text[start:boundary.start()])
            start = boundary.end()
    return [*sentences, text[start:]]


def _paragraph_cost(words: int, follows_text: bool, opening: str) -> float:
    cost = ((words - _TARGET_WORDS) / _TARGET_WORDS) ** 2
    if words < _MIN_PARAGRAPH_WORDS:
        cost += _SHORT_PARAGRAPH_COST
    if follows_text and _TRANSITION.match(opening):
        cost -= _TRANSITION_BONUS
    return cost


def _split_block(block: str) -> str:
    if "\n" in block or _LIST_ITEM.match(block) or len(block.split()) < _MIN_SPLIT_WORDS:
        return block
    sentences = _sentences(block)
    words = [len(sentence.split()) for sentence in sentences]
    # layouts[n] is the cheapest (cost, paragraphs) for the first n sentences.
    layouts = [(0.0, [])]
    for end in range(1, len(sentences) + 1):
        layouts.append(min(
            (
                layouts[start][0] + _paragraph_cost(sum(words[start:end]), start > 0, sentences[start]),
                [*layouts[start][1], " ".join(sentences[start:end])],
            )
            for start in range(end)
        ))
    return "\n\n".join(layouts[-1][1])


def split_long_paragraphs(text: str) -> str:
    """Break long paragraphs at sentence boundaries, keeping lists and existing breaks."""
    return "\n\n".join(_split_block(block) for block in text.split("\n\n"))
