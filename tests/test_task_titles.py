import json
import unittest
from unittest.mock import patch

import asr_server


class TaskTitleTest(unittest.TestCase):
    def format_titles(self, source, cleaned, titles):
        response = {"choices": [{"message": {"content": json.dumps(titles)}}]}
        with patch.object(asr_server, "_llm_chat", return_value=response):
            return asr_server._quote_task_titles(source, cleaned)

    def test_quotes_each_spoken_fragment_without_expanding(self):
        text = "Las tareas de Save Draft y Restore Session debes probarlas."
        self.assertEqual(self.format_titles(text, text, ["Save Draft", "Restore Session"]),
                         "Las tareas de «Save Draft» y «Restore Session» debes probarlas.")
        self.assertEqual(self.format_titles(text, text, ["Save Draft Automatically"]), text)

    def test_normalizes_existing_title_quotes_without_touching_following_words(self):
        text = "Hay una tarea que dice Exportar informe que quiero revisar."
        for left, right in [('"', '"'), ("«", "»"), ("“", "”")]:
            with self.subTest(left=left):
                cleaned = text.replace("Exportar informe", left + "Exportar informe" + right)
                self.assertEqual(self.format_titles(text, cleaned, ["Exportar informe"]),
                                 "Hay una tarea que dice «Exportar informe» que quiero revisar.")

    def test_description_including_the_cue_is_not_a_title(self):
        text = "Hay una tarea de comprobar los permisos que quiero revisar."
        for titles in ([], ["tarea de comprobar los permisos"]):
            self.assertEqual(self.format_titles(text, text, titles), text)

    def test_accepts_a_fenced_json_reply(self):
        text = "Hay una tarea que dice Exportar informe."
        reply = {"choices": [{"message": {"content": '```json\n["Exportar informe"]\n```'}}]}
        with patch.object(asr_server, "_llm_chat", return_value=reply):
            self.assertEqual(asr_server._quote_task_titles(text, text), "Hay una tarea que dice «Exportar informe».")

    def test_ordinary_dictation_needs_no_extra_inference(self):
        with patch.object(asr_server, "_llm_chat") as chat:
            self.assertEqual(asr_server._quote_task_titles("Hola.", "Hola."), "Hola.")
            chat.assert_not_called()
