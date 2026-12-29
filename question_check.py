"""Recover question marks the recognizer missed, one single-letter model answer per sentence."""

import math
import re
import unicodedata
from collections.abc import Callable


SYSTEM_PROMPT = """A speech recognizer transcribed someone dictating a chat message, usually to an assistant or a friend, in Spanish or English. It often writes a full stop where the speaker was asking something. You get the message with one sentence between >> and <<. Decide how the speaker said that sentence.
Q = the speaker is asking the reader something: a yes/no question, a question with qué/cómo/cuándo/cuánto/por qué, a proposal ("y si...", "te parece..."), or a request phrased as a question ("puedes...", "me explicas...").
S = the speaker is stating, explaining, ordering or exclaiming, or only mentions a question inside a statement ("no sé cómo...", "dime si...", "pregúntale cuándo...").
A sentence about what "you" did, know, think or can do ("has visto...", "sabes...", "crees que...") is normally Q, because people do not tell others what they themselves did. A sentence about "I" or "we" with its explanation is normally S. Use the rest of the message: "dime", "avísame" or "no estoy seguro" nearby suggests Q.
Answer with one letter."""
_EXAMPLES = (
    (">>Has visto el correo de Marta.<<", "Q"), (">>He visto el correo de Marta.<<", "S"),
    (">>Sabes a qué hora abre la farmacia.<<", "Q"), (">>No sé a qué hora abre la farmacia.<<", "S"),
    ("Ya he llegado. >>Queda alguien en la oficina.<< Es que no veo luz.", "Q"),
    (">>Queda alguien en la oficina, he visto luz.<<", "S"),
    (">>Y si quedamos el sábado.<<", "Q"), (">>Si quedamos el sábado, llevo yo la comida.<<", "S"),
    (">>Did you lock the door.<<", "Q"), (">>I locked the door.<<", "S"),
    (">>Vamos en coche o en tren.<<", "Q"), (">>Vamos en coche porque es más barato.<<", "S"),
    (">>Qué frío hace hoy.<<", "S"), (">>Dime qué te parece.<<", "S"), (">>Qué te parece.<<", "Q"),
    ("La cena está lista. >>Me pasas la sal.<<", "Q"),
    (">>Puedes entrar con esta llave.<<", "S"), (">>Puedes entrar un momento.<<", "Q"),
    (">>Has comprado todo lo que faltaba.<<", "Q"),
    (">>Es este el camino correcto.<<", "Q"), (">>Este es el camino correcto.<<", "S"),
    (">>Tiene arreglo la lavadora.<<", "Q"), (">>La lavadora tiene arreglo.<<", "S"),
    (">>No sería más fácil ir andando.<<", "Q"), (">>Qué distancia hay hasta el pueblo.<<", "Q"),
)
_THRESHOLD = 0.65
_CONTEXT_CHARS = 300
_SENTENCE_RE = re.compile(r"\S(?:[^.!?\n]|[.](?=\w))*[.!?]?")
_LIST_MARKER_RE = re.compile(r"(?:[-*+]|\d+[.)])\s")
_STATEMENT_OPENING_RE = re.compile(
    r"^(?:(?:y|pero|bueno|vale|pues|ademas|entonces|aparte|tambien|ahora|luego|despues|por favor|and|but|so)[\s,]+)*"
    r"(?:(?:me|nos) (?:gustaria|encantaria|pregunto)|quiero|queria|quisiera|necesito|"
    r"no (?:se|entiendo|recuerdo|sabia|tengo claro)|ya se|creo|"
    r"a lo mejor|quizas?|"
    r"dime|dile|avisame|preguntale|pregunta|averigua|mira|explicame|recuerdame|cuentame|"
    r"intenta|comprueba|revisa|calcula|compara|resume|investiga|analiza|escribe|anade|crea|prepara|actualiza|haz|"
    r"i (?:want|need|would|think|know|wonder)|tell me|let me know)\b"
)
_LEADING_CLAUSE_RE = re.compile(r"^(?:(?:por cierto|[a-z]+)[\s,]+)?(?:cuando|si|como|aunque|when|if)\b[^,]*,")
_ACCENTED_OPENING_RE = re.compile(r"\W*(?:\w+[\s,]+)?(?:cuándo|cómo|sí)\b")
_INDIRECT_REQUEST_RE = re.compile(r"\b(?:me gustaria|no se si|lo que (?:tu )?prefieras)\b")
_CONNECTORS = {"y", "pero", "bueno", "vale", "pues", "entonces", "and", "but", "so", "ok", "okay"}
# "Mándame", "échale", "revísalo": an accented verb with attached pronouns, or its short irregular forms.
_ATTACHED_PRONOUN_ORDER_RE = re.compile(
    r"(?!cuál)\w*[áéíóú]\w*(?:me|te|nos|lo|la|le)s?|(?:haz|pon|ten|ven|di|da|sal|ve)(?:me|te|nos|lo|la|le)s?"
)
_ENGLISH_QUESTION_OPENINGS = {
    "am", "any", "anyone", "are", "can", "could", "did", "do", "does", "had", "has", "have", "how", "is", "may", "might",
    "must", "shall", "should", "was", "were", "what", "when", "where", "which", "who", "whose", "why", "will", "would",
    "aren", "cannot", "couldn", "didn", "doesn", "don", "hasn", "haven", "isn", "shouldn", "wasn", "weren", "won", "wouldn",
}
_ENGLISH_WORDS = {
    "a", "and", "any", "are", "before", "can", "could", "did", "do", "does", "for", "have", "how", "i", "if", "in",
    "is", "it", "my", "of", "on", "or", "please", "should", "that", "the", "there", "this", "to", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}
_SPANISH_WORDS = {
    "a", "al", "algo", "con", "de", "del", "el", "en", "es", "esta", "ha", "has", "hay", "la", "las", "lo", "los",
    "me", "no", "o", "para", "por", "que", "se", "si", "te", "un", "una", "y",
}


class CheckStopped(Exception):
    """The caller cannot or will not judge more sentences."""


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _is_english(sentence: str) -> bool:
    words = re.findall(r"[a-z]+", _plain(sentence))
    if sentence.lower() != _plain(sentence):
        return False
    return sum(word in _ENGLISH_WORDS for word in words) > sum(word in _SPANISH_WORDS for word in words)


def _is_plain_statement(sentence: str) -> bool:
    plain = _plain(sentence)
    opening = next((word for word in re.findall(r"\w+", sentence.lower()) if word not in _CONNECTORS), "")
    if _is_english(sentence) and opening not in _ENGLISH_QUESTION_OPENINGS:
        return True
    if _ATTACHED_PRONOUN_ORDER_RE.fullmatch(opening):
        return True
    if _INDIRECT_REQUEST_RE.search(plain) or _STATEMENT_OPENING_RE.match(plain):
        return True
    return bool(_LEADING_CLAUSE_RE.match(plain)) and not _ACCENTED_OPENING_RE.match(sentence.lower())


def _candidates(text: str) -> list[re.Match]:
    return [
        sentence for sentence in _SENTENCE_RE.finditer(text)
        if not re.search(r"[¿?!:]", sentence[0])
        and not _LIST_MARKER_RE.match(sentence[0])
        and len(re.findall(r"\w+", sentence[0])) > 1
        and not _is_plain_statement(sentence[0])
    ]


def _as_question(sentence: str) -> str:
    body = sentence.rstrip(".")
    return f"{body}?" if _is_english(body) else f"¿{body[0].upper()}{body[1:]}?"


def messages(marked_text: str) -> list[dict]:
    """Build the request for a text whose sentence in question sits between >> and <<."""
    turns = [turn for example, answer in _EXAMPLES
             for turn in ({"role": "user", "content": example}, {"role": "assistant", "content": answer})]
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns, {"role": "user", "content": marked_text}]


def question_probability(result: dict) -> float:
    """Read how strongly a one-token reply prefers Q over S; no answer counts as S."""
    alternatives = result["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    weights = {"Q": 0.0, "S": 0.0}
    for alternative in alternatives:
        letter = alternative["token"].strip()
        if letter in weights:
            weights[letter] = max(weights[letter], math.exp(alternative["logprob"]))
    total = weights["Q"] + weights["S"]
    return weights["Q"] / total if total else 0.0


def _with_context(text: str, sentence: re.Match) -> str:
    """Mark the sentence inside its surroundings, cut at word boundaries so long texts stay cheap."""
    before, after = text[:sentence.start()], text[sentence.end():]
    if len(before) > _CONTEXT_CHARS:
        before = before[-_CONTEXT_CHARS:].partition(" ")[2]
    if len(after) > _CONTEXT_CHARS:
        after = after[:_CONTEXT_CHARS].rpartition(" ")[0]
    return f"{before}>>{sentence[0]}<<{after}"


def _reads_as_question(text: str, sentence: re.Match, ask: Callable[[str], float]) -> bool:
    alone = ask(f">>{sentence[0]}<<")
    if (alone + 1) / 2 < _THRESHOLD:
        return False
    if sentence[0] == text:
        return alone >= _THRESHOLD
    return (alone + ask(_with_context(text, sentence))) / 2 >= _THRESHOLD


def mark_questions(text: str, ask: Callable[[str], float]) -> str:
    """Turn a statement into a question when it reads as one on average, alone and in context.

    `ask` may raise CheckStopped: questions found so far keep their marks.
    """
    pieces, end = [], 0
    for sentence in _candidates(text):
        try:
            if not _reads_as_question(text, sentence, ask):
                continue
        except CheckStopped:
            break
        pieces += [text[end:sentence.start()], _as_question(sentence[0])]
        end = sentence.end()
    return "".join(pieces) + text[end:]
