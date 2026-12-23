import json
import unittest
from unittest.mock import patch

import asr_server as server


def response(text):
    return {"choices": [{"message": {"content": text}}]}


class CleanupEditValidationTest(unittest.TestCase):
    def run_cleanup(self, raw, edited, verdict="A"):
        with (
            patch.object(server, "ASR_POSTPROCESS_ENABLED", True),
            patch.object(server, "ASR_POSTPROCESS_VALIDATE_EDITS", True, create=True),
            patch.object(server, "_llm_chat", side_effect=[response(edited), verdict if isinstance(verdict, Exception) else response(verdict)]) as chat,
        ):
            result = server._postprocess_transcript(raw, fail_closed=True)
        return result, chat

    def test_v48_rejects_small_tense_and_person_changes_in_long_sentence(self):
        raw = "Otros no leemos tus mensajes, pero tú tampoco lees todo lo que mando."
        edited = "Otros no leen tus mensajes, pero tú tampoco lees todo lo que mandé."
        final, chat = self.run_cleanup(raw, edited, "B")
        self.assertEqual(final, raw)
        self.assertEqual(chat.call_count, 1)

    def test_v48_audits_accent_only_tense_change(self):
        raw = "Yo mando los documentos cuando termina la reunión."
        final, chat = self.run_cleanup(raw, raw.replace("mando", "mandó"), "B")
        self.assertEqual(final, raw)
        self.assertEqual(chat.call_count, 1)

    def test_v48_allows_audited_spelling_and_missing_function_words(self):
        pairs = [
            ("pedro me dicho que no le gusta tu actitud", "Pedro me ha dicho que no le gusta tu actitud."),
            ("Voy hablar con Ana después de la reunión.", "Voy a hablar con Ana después de la reunión."),
            ("La respuesta del serividor tarda mucho cuando hay varias conexiones.",
             "La respuesta del servidor tarda mucho cuando hay varias conexiones."),
        ]
        for raw, edited in pairs:
            with self.subTest(raw=raw):
                final, chat = self.run_cleanup(raw, edited)
                self.assertEqual(final, edited)
                self.assertEqual(chat.call_count, 2 if "serividor" in raw else 1)

    def test_v48_bounded_ir_and_tener_function_insertions_need_no_audit(self):
        for raw, edited in [
            ("Vamos revisar los documentos antes de continuar.", "Vamos a revisar los documentos antes de continuar."),
            ("Tienen comprobar los cambios antes de continuar.", "Tienen que comprobar los cambios antes de continuar."),
        ]:
            with self.subTest(raw=raw):
                final, chat = self.run_cleanup(raw, edited, "B")
                self.assertEqual(final, edited)
                self.assertEqual(chat.call_count, 1)

    def test_v48_punctuation_capitalization_and_numeric_format_skip_audit(self):
        pairs = [
            ("quiero que funcione", "Quiero que funcione."),
            ("La versión es cuatro punto cincuenta y ocho punto cero.", "La versión es 4.58.0."),
        ]
        for raw, edited in pairs:
            with self.subTest(raw=raw):
                final, chat = self.run_cleanup(raw, edited)
                self.assertEqual(final, edited)
                self.assertEqual(chat.call_count, 1)

    def test_v48_invalid_or_unavailable_audit_never_releases_rewrite(self):
        raw = "Guardo el informe en la carpeta que usamos para la reunión."
        for verdict in ("", "Sí", "A because it looks correct", RuntimeError("unavailable")):
            with self.subTest(verdict=str(verdict)):
                final, chat = self.run_cleanup(raw, raw.replace("informe", "archivo"), verdict)
                self.assertEqual(final, raw)
                self.assertEqual(chat.call_count, 2)

    def test_v48_preserves_irregular_forms_and_multiple_conjugation_families(self):
        for before, after in [("puedo", "podría"), ("voy", "fui"), ("somos", "eran"),
                              ("tenemos", "tuvimos"), ("envío", "envió"), ("hablo", "habló")]:
            raw = f"Yo {before} cuando termina la reunión."
            with self.subTest(before=before, after=after):
                final, chat = self.run_cleanup(raw, raw.replace(before, after))
                self.assertEqual(final, raw)
                self.assertEqual(chat.call_count, 1)

    def test_v48_keeps_repeated_negation_without_asking_model(self):
        raw = "No, no he dicho que el equipo deba reiniciarse ahora mismo."
        final, chat = self.run_cleanup(raw, raw.replace("No, no", "No"))
        self.assertEqual(final, raw)
        self.assertEqual(chat.call_count, 1)

    def test_v48_missing_lexicon_retains_source(self):
        raw = "Quiero que el equipo funcione correctamente."
        with patch.object(server, "_spanish_verb_lexicon", return_value=None):
            final, chat = self.run_cleanup(raw, raw.replace("equipo", "servidor"))
        self.assertEqual(final, raw)
        self.assertEqual(chat.call_count, 1)

    def test_v48_preserves_ambiguous_valid_forms_but_allows_missing_accent_spelling(self):
        raw = "Mañana revisare la configuración del teclado."
        final, chat = self.run_cleanup(raw, raw.replace("revisare", "revisaré"))
        self.assertEqual(final, raw)
        self.assertEqual(chat.call_count, 1)
        raw = "Si hubieramos tenido tiempo, lo habríamos probado."
        edited = raw.replace("hubieramos", "hubiéramos")
        final, chat = self.run_cleanup(raw, edited)
        self.assertEqual(final, edited)
        self.assertEqual(chat.call_count, 1)

    def test_rejected_verb_change_keeps_question_marks_and_other_corrections(self):
        raw = "Ya mando los documentos. Puedes revisar el serividor."
        edited = "Ya mandó los documentos. ¿Puedes revisar el servidor?"
        final, chat = self.run_cleanup(raw, edited, "A")
        self.assertEqual(final, "Ya mando los documentos. ¿Puedes revisar el servidor?")
        self.assertEqual(chat.call_count, 2)
        final, _ = self.run_cleanup(raw, edited, "B")
        self.assertEqual(final, "Ya mando los documentos. ¿Puedes revisar el serividor?")

    def test_unaccented_text_recovers_accents_only_with_other_evidence(self):
        for raw, edited in [
            ("el medico me explico que la operacion fue rapida", "El médico me explicó que la operación fue rápida."),
            ("mañana revisare la configuracion del teclado", "Mañana revisaré la configuración del teclado."),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(self.run_cleanup(raw, edited, "B")[0], edited)
        raw = "yo mando los documentos cuando termina la clase"
        self.assertEqual(self.run_cleanup(raw, "Yo mandó los documentos cuando termina la clase.")[0],
                         "Yo mando los documentos cuando termina la clase.")

    def test_missing_ha_is_restored_only_before_a_participle(self):
        self.assertEqual(self.run_cleanup("Se roto la lámpara y me dicho que no.", "Se ha roto la lámpara y me ha dicho que no.", "B")[0],
                         "Se ha roto la lámpara y me ha dicho que no.")
        for raw, edited in [("Lo dicho no cambia nada.", "Lo ha dicho no cambia nada."),
                            ("Me pregunto si vendrá.", "Me ha pregunto si vendrá.")]:
            with self.subTest(raw=raw):
                self.assertEqual(self.run_cleanup(raw, edited, "B")[0], raw)

    def test_audit_reads_only_the_changed_words_and_their_context(self):
        filler = " ".join(["palabra"] * 40)
        raw = f"{filler}. La respuesta del serividor tarda. {filler}."
        self.assertEqual(self.run_cleanup(raw, raw.replace("serividor", "servidor"))[0], raw.replace("serividor", "servidor"))
        _, chat = self.run_cleanup(raw, raw.replace("serividor", "servidor"))
        audited = json.loads(chat.call_args.args[0][1]["content"])
        self.assertIn("respuesta del serividor tarda", audited["RAW"])
        self.assertIn("respuesta del servidor tarda", audited["EDITED"])
        self.assertLess(len(audited["RAW"].split()), 35)
        for source, edited in (("uno dos", "uno dos tres"), ("uno uno", "uno"), ("a b c", "x y")):
            with self.subTest(source=source):
                self.assertEqual(server._changed_excerpts(source, edited), (source, edited))

    def test_restored_source_words_never_differ_from_the_source(self):
        source = "Oye, mando el informe hoy. Puedes mirarlo antes de comer."
        for edited in (
            "Oye, mandé el informe. ¿Puedes mirarlo antes de comer?",
            "Mando hoy el informe, oye. ¿Puedes mirarlo antes?",
            "¿Oye, por qué mando el informe hoy? Puedes mirarlo antes de comer.",
            "I will send the report today.", "", "¿?",
        ):
            with self.subTest(edited=edited):
                restored = server._restore_source_words(source, edited)
                self.assertEqual(server._comparison_words(restored), server._comparison_words(source))
        self.assertEqual(server._restore_source_words(source, "Oye, mandé el hoy. ¿Puedes mirarlo antes de comer?"),
                         "Oye, mando el informe hoy. ¿Puedes mirarlo antes de comer?")

    def test_v48_rejection_still_applies_explicit_question_control(self):
        final, _ = self.run_cleanup("Pregunta puedes revisar los documentos que mando.",
                                    "¿Puedes revisar los documentos que mandé?", "B")
        self.assertIn("mando", final)
        self.assertTrue(final.startswith("¿"))
        self.assertTrue(final.endswith("?"))

    def test_v48_disabled_validation_preserves_legacy_single_call(self):
        raw = "Yo mando el informe cuando termina la reunión."
        edited = raw.replace("mando", "mandé")
        with (
            patch.object(server, "ASR_POSTPROCESS_ENABLED", True),
            patch.object(server, "ASR_POSTPROCESS_VALIDATE_EDITS", False, create=True),
            patch.object(server, "_llm_chat", return_value=response(edited)) as chat,
        ):
            self.assertEqual(server._postprocess_transcript(raw), edited)
        self.assertEqual(chat.call_count, 1)


if __name__ == "__main__":
    unittest.main()
