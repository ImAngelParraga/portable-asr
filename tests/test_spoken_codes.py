import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import asr_server
from spoken_codes import parse_spoken_code


class SpokenCodeTest(unittest.TestCase):
    def assert_codes(self, examples, language="es"):
        for spoken, expected in examples.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(parse_spoken_code(spoken, language), expected)

    def test_digit_strings_join(self):
        self.assert_codes({
            "Tres, cuatro, dos, dos, cinco, seis, ocho.": "3422568",
            "3, 4, 2, 2, 5, 6, 8...": "3422568",
            "Dos ocho cero uno tres.": "28013",
            "cero, cero, siete, uno": "0071",
            "28013.": "28013",
            "612 345678": "612345678",
            "987-654-321": "987654321",
            "654 doble cero tres dos uno cuatro.": "654003214",
            "1234 5678 9012 3456": "1234567890123456",
        })

    def test_spanish_phone_groups_join(self):
        self.assert_codes({
            "612, 34, 56, 78.": "612345678",
            "612, 30 y 4, 50, y 6, 70, y 8.": "612345678",
            "6 doce 34 56 78": "612345678",
            "915-00 veintitrés once": "915002311",
            "seiscientos doce, treinta y cuatro, cincuenta y seis, setenta y ocho": "612345678",
            "Más treinta y cuatro, seis, uno, dos, tres, cuatro, cinco, seis, siete, ocho.": "+34612345678",
            "+34 612 34 56 78": "+34612345678",
        })

    def test_letter_codes_join_in_capitals(self):
        self.assert_codes({
            "A Z cuatro tres tres dos Zb ocho.": "AZ4332ZB8",
            "A Z4332 ZB8.": "AZ4332ZB8",
            "BX79QR1.": "BX79QR1",
            "HKK 105ml2": "HKK105ML2",
            "Y W3LP7.": "YW3LP7",
            "5, 7, 2, 1, 8, 3, 4, zeta": "5721834Z",
            "equis, i griega, doble uve, cuatro, dos": "XYW42",
        })

    def test_prefix_accepts_ambiguous_codes(self):
        self.assert_codes({
            "Modo código AZ4332ZB8.": "AZ4332ZB8",
            "Modo código de EATO1.": "DEATO1",
            "modo código. a de e cuatro tres": "ADE43",
            "Modo código 20, 30, 40": "203040",
            "modo codigo tres cuatro": "34",
            "Modo código GTX 1070": "GTX1070",
            "Modo código SOS12.": "SOS12",
            "Modo código CB12-345.": "CB12345",
        })
        self.assert_codes({"code mode a b one two": "AB12"}, "en")

    def test_language_is_optional(self):
        self.assert_codes({
            "Tres, cuatro, dos, dos": "3422",
            "Three, four, two, two": "3422",
        }, None)

    def test_ordinary_dictation_is_left_alone(self):
        self.assert_codes(dict.fromkeys((
            "", "Sí, te abro.", "De dos a tres.", "Dos o tres.", "Uno, dos, tres.", "42", "cuarenta y dos",
            "10, 20, 30, 40", "650, 700, 800", "1500, 20, 300", "2026-12-30", "1-2-3-4", "3.5", "2.500",
            "uno coma cinco", "GTX 1070", "RTX 3060 8 GB", "MP3.", "4x4", "15 km", "2 h 30 m", "A 3, 4, 5, 6",
            "AB-1234", "xyz guion nueve nueve nueve ocho", "código postal 28013", "Mi teléfono es 612 345 678",
            "Modo código", "Modo código es una función nueva.", "¿Tres, cuatro, dos, dos?", "ONG.", "A E I O U",
            "primero segundo tercero cuarto",
        )))

    def test_audio_response_is_verbatim_and_skips_the_model(self):
        with (
            patch.object(asr_server, "ASR_BEARER_TOKEN", "test-token"),
            patch.object(asr_server, "ASR_STOP_LLM_FOR_TRANSCRIPTION", False),
            patch.object(asr_server, "ASR_POSTPROCESS_ENABLED", True),
            patch.object(asr_server, "ASR_AUDIO_HISTORY_ENABLED", False),
            patch.object(asr_server, "_dispatch_transcription",
                         return_value=(["A Z cuatro tres tres dos Zb ocho."], {})),
            patch.object(asr_server, "_llm_chat") as llm,
            patch.object(asr_server, "unload_model"),
        ):
            response = TestClient(asr_server.app).post(
                "/v1/audio/transcriptions",
                headers={"Authorization": "Bearer test-token"},
                data={"model": "whisper-1", "language": "es"},
                files={"file": ("audio.wav", b"fake-audio", "audio/wav")},
            )
        self.assertEqual(response.json()["text"], "AZ4332ZB8")
        self.assertIs(response.json()["verbatim"], True)
        llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
