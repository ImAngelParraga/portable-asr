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

# Nouns that turn the following "uno" or "one" into a label ("paso 1").
_NUMBER_LABELS = frozenset("""
    apartado capítulo día ejercicio fase grupo jugador nivel número opción página parte paso punto sección tarea tipo
    versión chapter level number option page part phase player point section step task version
""".split())
_MONTHS = frozenset("""
    enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre
""".split())
_NUMBER_LINKS = frozenset("a al and hasta o or to y ,".split())
# Words that refer to a known group, so a small number after them reads as prose ("los dos").
_GROUP_WORDS = frozenset("""
    ellas ellos esas esos estas estos las los nosotras nosotros ustedes vosotras vosotros the these those
""".split())
_SENTENCE_EDGES = {"", ".", "!", "?", "¿", "¡", "\n"}
# Words that can precede a clock time ("a las 2").
_CLOCK_LEADS = frozenset("a de desde entre eran hacia hasta para sobre son y".split())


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


def _figure_positions(numbers: list) -> set[int]:
    """Token positions of cardinals, except a lone "uno" or "one", which may be a pronoun."""
    return {
        index for number in numbers
        if not number.is_ordinal and not (number.end - number.start == 1 and number.text == "1")
        for index in range(number.start, number.end)
    }


def _is_prose_number(words: list[str], index: int, value: str, figures: set[int]) -> bool:
    """Tell whether the one-word number at index reads better as a word than as a digit."""
    def is_figure(position: int) -> bool:
        return position in figures or 0 <= position < len(words) and words[position].isdigit()

    word = words[index]
    two_back, previous = ["", "", *words[:index]][-2:]
    following, second = [*words[index + 1:index + 3], "", ""][:2]
    if [previous, following, second] == ["de", "en", word] or words[max(0, index - 3):index] == ["de", word, "en"]:
        return True
    if (
        is_figure(index - 1) or is_figure(index + 1)
        or previous in _NUMBER_LINKS and is_figure(index - 2)
        or following in _NUMBER_LINKS and is_figure(index + 2)
    ):
        return False
    if value == "0":
        return previous in {"de", "desde"}
    if value == "1":
        ratio = (following, second) == ("de", "cada") and is_figure(index + 3)
        return not (ratio or previous in _NUMBER_LABELS or following == "de" and second in _MONTHS)
    if previous in _GROUP_WORDS:
        return not (previous == "las" and two_back in _CLOCK_LEADS)
    opener = two_back if previous == "y" else previous
    return (two_back, previous) == ("una", "de") or following == "," and opener in _SENTENCE_EDGES


def _format_cardinals(text: str, language: str, *, auto: bool) -> str:
    words = [_Word(match) for match in _TOKENS.finditer(text)]
    replacements = []
    end = 0
    standalone = text.strip(" .!?\t\n").lower()
    numbers = list(find_numbers(words, language, threshold=0))
    figures = _figure_positions(numbers)
    lowered = [word.match.group().lower() for word in words]
    for number in numbers:
        first = words[number.start].match
        last = words[number.end - 1].match
        phrase = text[first.start():last.end()].lower()
        if number.is_ordinal or (phrase in _ARTICLES and standalone != phrase):
            continue
        single_digit = number.end - number.start == 1 and len(number.text) == 1
        if single_digit and standalone != phrase and _is_prose_number(lowered, number.start, number.text, figures):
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
