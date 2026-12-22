"""Format cardinal numbers in ordinary audio dictation."""

import re

from text_to_num import Token, find_numbers


# Keep identifiers, addresses, paths and existing numeric literals in one token.
_TOKENS = re.compile(r"`[^`\n]+`|(?:https?://|/)[^\s]+|\w+(?:[./@:+-]\w+)*|[^\w\s]|\n")
_ARTICLES = {"un", "una"}
_SENTENCE_BREAKS = re.compile(r"[.!?\n]")
# Words that mark a sentence as Spanish; omits those common in English text.
_SPANISH_CUES = frozenset("""
    algo aquí calma claro como confianza cuando cuenta cuidado de del el en esa ese eso esta está
    este esto fe le lista listo mi mucha mucho muy más para paciencia pero por preparada preparado
    que respeto se si siempre sin su te tu un una y ánimo
""".split())
_SINGLE_DIGITS = {
    lang: {word: str(i) for i, word in enumerate(words.split())}
    for lang, words in {
        "es": "cero uno dos tres cuatro cinco seis siete ocho nueve",
        "en": "zero one two three four five six seven eight nine",
    }.items()
}


class _Word(Token):
    def __init__(self, match: re.Match):
        self.match = match

    def not_a_number_part(self) -> bool:
        # The English parser reads "o" as zero, but Spanish speech can arrive tagged as English.
        return self.match.group().lower() in {"unos", "unas", "o"}

    def text(self) -> str:
        word = self.match.group()
        if word.casefold() in {"veintiún", "veintiun"}:
            return "veintiuno"
        return word


def _in_spanish_sentence(text: str, start: int, end: int) -> bool:
    before = _SENTENCE_BREAKS.split(text[:start])[-1]
    after = _SENTENCE_BREAKS.split(text[end:], maxsplit=1)[0]
    return not _SPANISH_CUES.isdisjoint(re.findall(r"\w+", f"{before} {after}".lower()))


def _format_cardinals(text: str, language: str, *, auto: bool) -> str:
    words = [_Word(match) for match in _TOKENS.finditer(text)]
    replacements = []
    end = 0
    standalone = text.strip(" .!?\t\n").lower()
    for number in find_numbers(words, language, threshold=0):
        first = words[number.start].match
        last = words[number.end - 1].match
        phrase = text[first.start():last.end()].lower()
        if number.is_ordinal or (phrase in _ARTICLES and standalone != phrase):
            continue
        if auto and language == "es" and phrase == "once" and standalone != phrase:
            continue
        # "Ten" is also the Spanish imperative of "tener".
        if language == "en" and phrase == "ten" and _in_spanish_sentence(text, first.start(), last.end()):
            continue
        # A written multiplier can precede a spoken scale ("20 mil").
        if number.start and words[number.start - 1].text().isdigit() and first.group().lower() in {
            "mil", "millón", "millones", "hundred", "thousand", "million", "billion",
        }:
            continue
        if re.search(r"\by (?:un|una)$", phrase) and not re.search(
            r"\b(?:treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa) y (?:un|una)$", phrase
        ):
            continue
        if phrase == "ciento" and number.start and words[number.start - 1].text().lower() == "por":
            continue
        replacements.extend((text[end:first.start()], number.text))
        end = last.end()
    return "".join([*replacements, text[end:]])


def format_dictated_numbers(text: str, language: str | None) -> str:
    locale = (language or "auto").lower().split("-")[0]
    languages = ("es", "en") if locale == "auto" else (locale,)
    if locale != "auto" and locale not in _SINGLE_DIGITS:
        return text
    for lang in languages:
        # A field dictated digit by digit may start with any number of zeros.
        words = text.strip().removesuffix(".").lower().split()
        digits = _SINGLE_DIGITS[lang]
        if words and all(word in digits or re.fullmatch(r"[0-9]", word) for word in words):
            return "".join(digits.get(word, word) for word in words)
        text = _format_cardinals(text, lang, auto=locale == "auto")
    if re.fullmatch(r"\d+(?:[.,]\d+)*\.", text):
        return text[:-1]
    return text
