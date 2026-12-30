"""Join recordings that only spell a code, phone number or other digit string."""

import re

from text_to_num import Token, find_numbers

from spoken_commands import SPOKEN_LETTERS


_PREFIX = re.compile(r"^\s*(?:modo\s+c[oó]digo|code\s+mode)\b[\s.,:;]*", re.IGNORECASE)
# Recognition can write "treinta y cuatro" as "30 y 4".
_SPLIT_TENS = re.compile(r"\b([3-9])0,? y ([1-9])\b")
_DOUBLE_ZERO = re.compile(r"\bdoble (?:cero|0)\b", re.IGNORECASE)
_PAUSE = re.compile(r"[.,;:…]+(?=\s|$)")
_WORDS = re.compile(r"[^\W_]+|,")
_INITIALS = re.compile(r"[A-ZÑ]{2,4}|[A-ZÑ][b-df-hj-np-tv-zñ]{1,2}")
_SPANISH_PHONE = re.compile(r"(?:34)?[6-9]\d{8}")
# Letter names that are not also common Spanish words.
_CLEAR_LETTER_NAMES = frozenset({
    "be", "ce", "efe", "ge", "hache", "jota", "ka", "ele", "eme", "ene", "eñe", "pe", "cu", "erre",
    "uve", "doble u", "doble uve", "equis", "i griega", "zeta",
})
_MIN_SPOKEN_DIGITS = 4
_MIN_GROUPED_DIGITS = 9
_MIN_CODE_LENGTH = 5


class _Word(Token):
    def __init__(self, word: str):
        self.word = word

    def text(self) -> str:
        return self.word

    def not_a_number_part(self) -> bool:
        # The English parser reads "o" as zero.
        return self.word.lower() == "o"


def _letter_at(words: list[str], index: int, explicit: bool) -> tuple[str, int] | None:
    """Read a spelled letter, initials or a mixed chunk, with the number of words it takes."""
    names = SPOKEN_LETTERS if explicit else _CLEAR_LETTER_NAMES
    pair = " ".join(words[index:index + 2]).lower()
    if pair in names:
        return SPOKEN_LETTERS[pair], 2
    word = words[index]
    if _INITIALS.fullmatch(word) or len(word) == 1 and word.isupper():
        return word, 1
    if any(map(str.isdigit, word)) and any(map(str.isalpha, word)):
        return word, 1
    if explicit and word.isupper():
        return word, 1
    return (SPOKEN_LETTERS[word.lower()], 1) if word.lower() in names else None


def _code_chunks(text: str, language: str, explicit: bool) -> list[str] | None:
    """Split text into code chunks, or return None when any word is not part of a code."""
    words = _WORDS.findall(text)
    numbers = {number.start: number for number in find_numbers([_Word(word) for word in words], language, threshold=0)}
    chunks = []
    index = 0
    while index < len(words):
        word = words[index]
        if word == ",":
            index += 1
        elif word.isdecimal():
            chunks.append(word)
            index += 1
        elif index in numbers:
            number = numbers[index]
            if number.is_ordinal or not number.text.isdecimal():
                return None
            # The parser joins leading zeros to the number after them.
            significant = number.text.lstrip("0")
            chunks.extend("0" * (len(number.text) - len(significant)))
            chunks.extend([significant] if significant else [])
            index = number.end
        elif letter := _letter_at(words, index, explicit):
            chunks.append(letter[0].upper())
            index += letter[1]
        else:
            return None
    return chunks


def _is_digit_string(chunks: list[str], *, paused: bool, hyphenated: bool) -> bool:
    """Tell digits meant as one string from a list of quantities."""
    digits = "".join(chunks)
    sizes = set(map(len, chunks))
    if len(chunks) == 1:
        return len(digits) >= _MIN_SPOKEN_DIGITS
    if sizes == {1} and not hyphenated:
        return len(chunks) >= _MIN_SPOKEN_DIGITS
    if paused:
        return len(sizes) > 1 and _SPANISH_PHONE.fullmatch(digits) is not None
    return len(digits) >= _MIN_GROUPED_DIGITS


def _is_letter_code(chunks: list[str]) -> bool:
    """Tell a spelled code from names and measures such as "GTX 1070"."""
    code = "".join(chunks)
    letters = sum(map(str.isalpha, code))
    if len(code) < _MIN_CODE_LENGTH or letters == len(code):
        return False
    # A lone opening vowel or "Y" can be a word with a sentence capital.
    if letters == 1 and chunks[0] in {"A", "E", "O", "U", "Y"}:
        return False
    spelled = sum(len(chunk) == 1 or not (chunk.isalpha() or chunk.isdecimal()) for chunk in chunks)
    return spelled * 2 >= len(chunks)


def parse_spoken_code(text: str, language: str | None = None) -> str | None:
    """Return the joined code when the whole recording is one, else None."""
    prefix = _PREFIX.match(text)
    explicit = prefix is not None
    body = _PAUSE.sub(",", text[prefix.end():] if prefix else text).strip(" ,\n")
    body = _DOUBLE_ZERO.sub("cero cero", _SPLIT_TENS.sub(r"\1\2", body))
    plus = re.match(r"(?:más\s+|\+\s*)(?=\w)", body, re.IGNORECASE)
    if plus:
        body = body[plus.end():]
    if not explicit and re.search(r"[^\w\s,-]|_|(?<!\d)-|-(?!\d)", body):
        return None

    locale = (language or "auto").lower().split("-")[0]
    for candidate in ("es", "en") if locale == "auto" else (locale,):
        if candidate not in {"es", "en"}:
            return None
        chunks = _code_chunks(body, candidate, explicit)
        if chunks:
            break
    else:
        return None

    code = "".join(chunks)
    hyphenated = "-" in body
    if code.isdecimal():
        accepted = _is_digit_string(chunks, paused="," in body, hyphenated=hyphenated)
    else:
        accepted = not hyphenated and not plus and _is_letter_code(chunks)
    if not (explicit or accepted):
        return None
    return f"+{code}" if plus else code
