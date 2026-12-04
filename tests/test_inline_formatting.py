import unittest
from unittest.mock import patch

import asr_server


class InlineFormattingTest(unittest.TestCase):
    def cleanup(self, raw, output):
        with (
            patch.object(asr_server, "ASR_POSTPROCESS_ENABLED", True),
            patch.object(asr_server, "_llm_chat", return_value={
                "choices": [{"message": {"content": output}}],
            }) as chat,
        ):
            result = asr_server._postprocess_transcript(raw)
        return result, chat.call_args.args[0][-1]["content"]

    def test_v61_separator_preserves_period_and_name(self):
        raw = "Borrar Max Exposure. Espacio guión, espacio ángel."
        expected = "Borrar Max Exposure. - Ángel"
        for output in (raw, "Borrar Max Exposure. Espacio – ángel.", "Borrar Max Exposure. ángel",
                       "Borrar Max Exposure. - ángel.", expected + ".", expected):
            with self.subTest(output=output):
                result, prompt = self.cleanup(raw, output)
                self.assertEqual(result, expected)
                self.assertIn(expected, prompt)

    def test_v61_bilingual_and_explicit_period(self):
        for raw, expected in (
            ("Delete Max Exposure space dash space Angel", "Delete Max Exposure - Angel"),
            ("Borrar Max Exposure punto espacio guion espacio Ángel", "Borrar Max Exposure. - Ángel"),
            ("uno espacio guion espacio dos espacio guion espacio tres", "uno - dos - tres"),
        ):
            with self.subTest(raw=raw):
                result, prompt = self.cleanup(raw, raw)
                self.assertEqual(result, expected)
                self.assertIn(expected, prompt)

    def test_v61_preserves_ordinary_mentions(self):
        for raw in (
            "Necesito espacio para escribir el guion.",
            'Dijo "espacio guion espacio" en voz alta.',
            'Dijo «uno espacio guion espacio dos» en voz alta.',
            "The space before the dash matters.",
            "La secuencia espacio guion espacio representa un separador.",
        ):
            with self.subTest(raw=raw):
                result, prompt = self.cleanup(raw, raw)
                self.assertEqual(result, raw)
                self.assertIn(raw, prompt)

    def test_v61_keeps_normal_cleanup_and_raw_failure_contract(self):
        raw = "borrar Max Exposure espacio guion espacio Ángel"
        result, _ = self.cleanup(raw, "Borrar Max Exposure - Ángel.")
        self.assertEqual(result, "Borrar Max Exposure - Ángel.")
        with patch.object(asr_server, "ASR_POSTPROCESS_ENABLED", False):
            self.assertEqual(asr_server._postprocess_transcript(raw), raw)
        with (
            patch.object(asr_server, "ASR_POSTPROCESS_ENABLED", True),
            patch.object(asr_server, "_llm_chat", side_effect=RuntimeError("offline")),
        ):
            self.assertEqual(asr_server._postprocess_transcript(raw), raw)
