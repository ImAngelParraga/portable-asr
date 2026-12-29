import math
import unittest
from unittest.mock import patch

import asr_server as server
import question_check


def answer(probability):
    letters = [("Q", probability), ("S", 1 - probability)]
    return {"choices": [{"message": {"content": "Q"}, "logprobs": {"content": [{"top_logprobs": [
        {"token": token, "logprob": math.log(value)} for token, value in letters if value
    ]}]}}]}


class QuestionCheckTest(unittest.TestCase):
    def mark(self, text, questions=(), out_of_context=()):
        """Answer Q for the listed sentences; the second list reads as a question only on its own."""
        self.asked = []

        def ask(marked):
            self.asked.append(marked)
            sentence = marked[marked.index(">>") + 2:marked.index("<<")]
            alone = marked == f">>{sentence}<<"
            return float(sentence in questions or (alone and sentence in out_of_context))

        return question_check.mark_questions(text, ask)

    def test_marks_only_sentences_that_read_as_questions(self):
        self.assertEqual(
            self.mark("Ya he subido la versión 3.5. puedes mirarla. Luego hablamos.", ["puedes mirarla."]),
            "Ya he subido la versión 3.5. ¿Puedes mirarla? Luego hablamos.",
        )

    def test_context_can_veto_an_isolated_reading(self):
        text = "Queda pan. Compro más mañana."
        self.assertEqual(self.mark(text, out_of_context=["Queda pan."]), text)
        self.assertIn(">>Queda pan.<< Compro más mañana.", self.asked)

    def test_statements_are_asked_once(self):
        self.mark("El informe está listo. La reunión es mañana.")
        self.assertEqual(self.asked, [">>El informe está listo.<<", ">>La reunión es mañana.<<"])

    def test_indirect_questions_and_existing_marks_are_never_asked(self):
        text = ("No sé cómo funciona. Dime si vienes. Me gustaría que lo miraras. Cuando llegues, avísame. "
                "¿Vienes? Vale. Qué bien!\n- Comprar pan")
        self.assertEqual(self.mark(text), text)
        self.assertEqual(self.asked, [])

    def test_orders_and_english_statements_are_never_asked(self):
        for text in ("Mándame la factura.", "Y tradúceme este párrafo.", "Hazme un resumen.", "Échales un vistazo.",
                     "Revísalo cuando puedas.", "Give me three ideas for the party.", "We should wait until Monday.",
                     "Please check the tools before continuing."):
            with self.subTest(text=text):
                self.assertEqual(self.mark(text, [text]), text)
                self.assertEqual(self.asked, [])
        for text in ("Cuáles te gustan.", "Dónde está el cable.", "And should we wait for them.", "Me mandas la factura.", "Dais clase hoy."):
            with self.subTest(text=text):
                self.assertTrue(self.mark(text, [text]).endswith("?"))

    def test_orders_that_look_like_third_person_are_never_asked(self):
        for text in ("Intenta estimar la superficie de la casa en base a esto.", "Y luego comprueba si funciona con el móvil.",
                     "Resume este documento en tres puntos.", "Añade un botón para cerrar la ventana."):
            with self.subTest(text=text):
                self.assertEqual(self.mark(text, [text]), text)
                self.assertEqual(self.asked, [])
        for text in ("Funciona bien el micrófono.", "Ahora funciona el micrófono.", "Cambia algo si lo hago mañana.", "Intentas venir mañana."):
            with self.subTest(text=text):
                self.assertTrue(self.mark(text, [text]).endswith("?"))

    def test_offers_and_suppositions_are_never_asked(self):
        for text in ("Por cierto, si te apetece probarlo, dímelo y te paso una clave.",
                     "A lo mejor te pido clases y todo.", "Quizás me paso luego."):
            with self.subTest(text=text):
                self.assertEqual(self.mark(text, [text]), text)
                self.assertEqual(self.asked, [])

    def test_accented_openings_with_a_comma_are_still_asked(self):
        self.assertEqual(self.mark("Cómo lo ves, por cierto.", ["Cómo lo ves, por cierto."]), "¿Cómo lo ves, por cierto?")

    def test_english_questions_have_no_opening_mark(self):
        self.assertEqual(self.mark("Did you send the file.", ["Did you send the file."]), "Did you send the file?")

    def test_context_is_limited_in_long_texts(self):
        text = f"{'antes ' * 200}fin. Queda pan. {'luego ' * 200}fin."
        self.mark(text, ["Queda pan."])
        in_context = next(marked for marked in self.asked if marked.count(">>Queda pan.<<") and len(marked) > 30)
        self.assertLess(len(in_context), 620)
        self.assertTrue(in_context.startswith("antes ") and in_context.endswith(" luego"))

    def test_stopping_keeps_the_marks_already_found(self):
        def ask(marked):
            if ">>Segunda" in marked:
                raise question_check.CheckStopped
            return 1.0

        self.assertEqual(question_check.mark_questions("Vienes hoy. Segunda frase aquí. Vienes mañana.", ask),
                         "¿Vienes hoy? Segunda frase aquí. Vienes mañana.")

    def test_service_stops_asking_after_the_budget(self):
        raw = "Te ha llegado el paquete. Has cenado ya."
        with patch.object(server, "ASR_POSTPROCESS_QUESTION_CHECK_BUDGET", -1):
            final, chat = self.cleanup(raw, raw)
        self.assertEqual((final, chat.call_count), (raw, 1))

    def cleanup(self, raw, model_output, *answers, enabled=True):
        replies = [{"choices": [{"message": {"content": model_output}}]}, *answers]
        with (
            patch.multiple(server, ASR_POSTPROCESS_ENABLED=True, ASR_POSTPROCESS_QUESTION_CHECK=enabled),
            patch.object(server, "_llm_chat", side_effect=replies) as chat,
        ):
            return server._postprocess_transcript(raw, fail_closed=True), chat

    def test_service_marks_a_question_the_cleanup_missed(self):
        raw = "Te ha llegado el paquete."
        final, chat = self.cleanup(raw, raw, answer(0.9))
        self.assertEqual(final, "¿Te ha llegado el paquete?")
        self.assertTrue(chat.call_args.kwargs["letter_probabilities"])
        self.assertEqual(self.cleanup(raw, raw, answer(0.1))[0], raw)

    def test_service_keeps_the_text_when_the_check_is_off_or_fails(self):
        raw = "Te ha llegado el paquete."
        final, chat = self.cleanup(raw, raw, enabled=False)
        self.assertEqual((final, chat.call_count), (raw, 1))
        for failure in (TimeoutError(), {"choices": [{"message": {"content": "Q"}}]}):
            with self.subTest(failure=type(failure).__name__):
                self.assertEqual(self.cleanup(raw, raw, failure)[0], raw)


if __name__ == "__main__":
    unittest.main()
