import unittest
from unittest.mock import patch

import asr_server


class SpokenNumbersAndSpellingTest(unittest.TestCase):
    def postprocess(self, raw, model_output):
        result = {"choices": [{"message": {"content": model_output}}], "usage": {}}
        with (
            patch.object(asr_server, "ASR_POSTPROCESS_ENABLED", True),
            patch.object(asr_server, "_llm_chat", return_value=result),
        ):
            return asr_server._postprocess_transcript(raw)

    def test_v20_spoken_version_number_survives_cleanup(self):
        self.assertEqual(
            self.postprocess("cuatro punto cincuenta y ocho punto cero", "4.58.0"),
            "4.58.0",
        )

    def test_v20_wrong_number_is_rejected(self):
        raw = "versión cuatro punto cincuenta y ocho punto cero"
        self.assertEqual(self.postprocess(raw, "Versión 4.59.0"), raw)

    def test_v59_numbered_point_references_keep_the_noun(self):
        for raw, model_output, expected in (
            ("revisa el punto 4", "Revisa el.4.", "Revisa el punto 4."),
            ("sigue con el punto cuatro", "Sigue con el .4.", "Sigue con el punto 4."),
            ("pasa al punto treinta y dos", "Pasa al 32.", "Pasa al punto 32."),
            ("habla del punto 4.2", "Habla del.4.2.", "Habla del punto 4.2."),
            ("el punto 4", "el punto 4", "el punto 4"),
            ("el punto cuatro", "el punto cuatro", "el punto 4"),
            ("revisa ese punto 5", "Revisa ese.6.", "revisa ese punto 5"),
            ("revisa el punto 4 y el punto 4", "Revisa el.4 y el.4.",
             "Revisa el punto 4 y el punto 4."),
        ):
            with self.subTest(raw=raw, model_output=model_output):
                self.assertEqual(self.postprocess(raw, model_output), expected)

    def test_v59_period_and_dotted_literals_still_format(self):
        for raw, cleaned in (
            ("terminamos punto cuatro personas se apuntaron", "Terminamos. 4 personas se apuntaron."),
            ("la medida es tres punto cinco", "La medida es 3.5."),
            ("usa el archivo informe punto 4", "Usa el archivo informe.4."),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self.postprocess(raw, cleaned), cleaned)

    def test_v20_spoken_hundreds_and_english_numbers(self):
        self.assertEqual(
            self.postprocess("doscientos euros", "200 euros"),
            "200 €",
        )
        self.assertEqual(
            self.postprocess("four point fifty eight point zero", "4.58.0"),
            "4.58.0",
        )

    def test_v20_number_in_sentence_keeps_other_words(self):
        raw = "instala versión cuatro punto cincuenta y ocho punto cero mañana"
        self.assertEqual(
            self.postprocess(raw, "Instala versión 4.58.0 mañana."),
            "Instala versión 4.58.0 mañana.",
        )
        self.assertEqual(self.postprocess(raw, "Instala versión 4.58.0 hoy."), raw)

    def test_v26_code_digit_sequence_and_hyphen_survive_cleanup(self):
        raw = "aparece un error con error code xyz guión nueve nueve nueve ocho"
        expected = "Aparece un error con error code xyz-9998."
        self.assertEqual(self.postprocess(raw, expected), expected)

    def test_v26_code_digits_are_prepared_even_when_model_keeps_words(self):
        raw = "error code xyz guión nueve nueve nueve ocho"
        self.assertEqual(self.postprocess(raw, raw), "error code xyz-9998")

    def test_v26_code_hyphen_is_restored_from_space_only_output(self):
        raw = "error code xyz guión nueve nueve nueve ocho"
        self.assertEqual(self.postprocess(raw, "Error code xyz 9998."), "Error code xyz-9998.")

    def test_v26_code_digits_preserve_leading_zeros_and_english(self):
        for raw, expected in (
            ("código xyz guion cero cero uno dos", "código xyz-0012"),
            ("error code xyz dash zero zero one two", "error code xyz-0012"),
            ("xyz guion nueve nueve nueve ocho", "xyz-9998"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self.postprocess(raw, expected), expected)

    def test_v26_wrong_code_digits_and_surrounding_words_are_rejected(self):
        raw = "error code xyz guion cero cero uno dos mañana"
        for output in ("error code xyz-0013 mañana", "error code xyz-12 mañana", "error code xyz-0012 hoy"):
            with self.subTest(output=output):
                self.assertEqual(self.postprocess(raw, output), "error code xyz-0012 mañana")

    def test_v26_ordinary_digit_sequences_are_not_joined(self):
        for raw in ("cuento uno dos tres", "dijo guion nueve nueve veces", "el código tiene nueve nueve ocho", "código xyz guion treinta y dos", "code xyz dash one two hundred"):
            with self.subTest(raw=raw):
                self.assertEqual(self.postprocess(raw, raw), raw)

    def test_v37_ticket_chunks_and_case_survive_full_cleanup(self):
        raw = "Parece que es debido a los cambios de la tarea ZD guión veinte dos tres cuatro."
        expected = "Parece que es debido a los cambios de la tarea ZD-20234."
        for output in (raw, expected, expected.replace("ZD-", "zd-"),
                       expected.replace("ZD-", "ZD "), expected.replace("20234", "2234")):
            with self.subTest(output=output):
                self.assertEqual(self.postprocess(raw, output), expected)

    def test_v37_chunk_order_leading_zeros_and_ticket_context(self):
        for raw, expected in (
            ("ZD guión veinte dos tres cuatro", "ZD-20234"),
            ("revisa la tarea ZD guion cero veinte dos tres cuatro mañana",
             "revisa la tarea ZD-020234 mañana"),
            ("ticket AB guion veintidós tres cuatro", "ticket AB-2234"),
            ("issue AB guion 20 dos tres cuatro", "issue AB-20234"),
            ("código xyz guion veinte dos tres cuatro", "código xyz-20234"),
            ("code AB dash zero zero one two", "code AB-0012"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self.postprocess(raw, raw), expected)
                self.assertEqual(self.postprocess(raw, expected), expected)

    def test_v37_existing_uppercase_code_survives_model_lowercasing(self):
        raw = "revisa ZD-20234 mañana"
        self.assertEqual(self.postprocess(raw, raw.lower()), raw)

    def test_v37_changed_ticket_digits_or_context_are_rejected(self):
        raw = "revisa la tarea ZD guion cero veinte dos tres cuatro mañana"
        expected = "revisa la tarea ZD-020234 mañana"
        for output in (expected.replace("020234", "20234"),
                       expected.replace("020234", "02234"),
                       expected.replace("mañana", "hoy"),
                       expected.replace("ZD-", "AB-")):
            with self.subTest(output=output):
                self.assertEqual(self.postprocess(raw, output), expected)

    def test_v37_ambiguous_counts_and_unsupported_cardinals_remain_literal(self):
        for raw in ("dijo guion veinte dos veces", "cuento veinte dos tres cuatro",
                    "tarea ZD guion treinta y dos", "código xyz guion uno doscientos",
                    "código xyz guion veinte dos mil"):
            with self.subTest(raw=raw):
                self.assertEqual(self.postprocess(raw, raw), raw)

    def test_v27_spoken_alphanumeric_table_prefix_survives_cleanup(self):
        raw = "Creo que en la tabla b dos b barra baja sample barra baja game barra baja history ya tenemos estos campos. Me gustaría que hicieras algo similar."
        expected = "Creo que en la tabla b2b_sample_game_history ya tenemos estos campos. Me gustaría que hicieras algo similar."
        for output in (expected, raw, expected.replace("b2b_sample_game_history", "b2b sample game history")):
            with self.subTest(output=output):
                self.assertEqual(self.postprocess(raw, output), expected)

    def test_v27_bilingual_alphanumeric_prefix_and_leading_zeros(self):
        for raw, expected in (
            ("table b two b underscore records", "table b2b_records"),
            ("tabla x cero cero uno y guion history", "tabla x001y-history"),
            ("b dos b barra baja history", "b2b_history"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self.postprocess(raw, expected), expected)
                self.assertEqual(self.postprocess(raw, raw), expected)

    def test_v27_wrong_table_number_or_surrounding_content_is_rejected(self):
        raw = "tabla b dos b barra baja history mañana"
        for output in ("tabla b3b_history mañana", "tabla b2b_history hoy", "tabla b2b_archive mañana"):
            with self.subTest(output=output):
                self.assertEqual(self.postprocess(raw, output), "tabla b2b_history mañana")

    def test_v27_ordinary_spoken_letters_and_numbers_remain_literal(self):
        for raw in ("de a dos b", "b dos b", "dijo b dos b guion history ayer"):
            with self.subTest(raw=raw):
                self.assertEqual(asr_server._prepare_spoken_alphanumeric_literals(raw), raw)

    def test_v21_spelling_joins_lowercase_in_sentence(self):
        raw = "escribe deletreo eme a erre i a fin de deletreo aquí"
        self.assertEqual(asr_server._prepare_spelled_words(raw), "escribe maria aquí")
        self.assertEqual(self.postprocess(raw, "Escribe maria aquí."), "Escribe maria aquí.")

    def test_v21_spelling_preserves_enye_and_following_words(self):
        self.assertEqual(
            asr_server._prepare_spelled_words("deletreo pe e eñe a fin de deletreo después"),
            "peña después",
        )

    def test_v21_explicit_accent_is_preserved(self):
        self.assertEqual(
            asr_server._prepare_spelled_words(
                "deletreo eme a erre i con tilde a fin de deletreo"
            ),
            "maría",
        )

    def test_v21_english_letter_names_and_initials(self):
        self.assertEqual(
            asr_server._prepare_spelled_words(
                "write spell em ay ar eye ay end spelling here"
            ),
            "write maria here",
        )
        self.assertEqual(
            self.postprocess("write spell M A R I A end spelling here", "Write MARIA here."),
            "Write maria here.",
        )
        self.assertEqual(
            asr_server._prepare_spelled_words("spell double you eye en end spelling"),
            "win",
        )

    def test_v21_prompt_preserves_english_spelling_context(self):
        self.assertIn("Raw: write maria here\nClean: Write Maria here.", asr_server.DEFAULT_POSTPROCESS_PROMPT)

    def test_v21_incomplete_or_unclear_spelling_remains_raw(self):
        for raw in ("deletreo eme a erre", "deletreo eme palabra fin de deletreo"):
            with self.subTest(raw=raw):
                self.assertEqual(asr_server._prepare_spelled_words(raw), raw)

    def test_v21_wrong_spelling_is_rejected(self):
        raw = "escribe deletreo eme a erre i a fin de deletreo aquí"
        self.assertEqual(self.postprocess(raw, "Escribe mario aquí."), "escribe maria aquí")

    def test_v21_block_capitals_are_reduced(self):
        raw = "escribe deletreo eme a erre i a fin de deletreo aquí"
        self.assertEqual(self.postprocess(raw, "Escribe MARIA aquí."), "Escribe maria aquí.")

    def test_v21_spelling_inside_list_item(self):
        raw = "comprar lista de ítems pan nuevo ítem deletreo pe e eñe a fin de deletreo"
        self.assertEqual(
            self.postprocess(raw, "Comprar:\n\n- Pan\n- Peña"),
            "Comprar:\n\n- Pan\n- Peña",
        )


if __name__ == "__main__":
    unittest.main()
