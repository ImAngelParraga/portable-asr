import unittest

from paragraphs import split_long_paragraphs


def sentence(words: int, opening: str = "Palabra") -> str:
    return " ".join([opening, *["palabra"] * (words - len(opening.split()))]) + "."


def paragraph_lengths(text: str) -> list[int]:
    return [len(paragraph.split()) for paragraph in text.split("\n\n")]


class ParagraphsTest(unittest.TestCase):
    def test_long_sentences_are_balanced(self):
        text = " ".join(map(sentence, (37, 12, 12, 47, 27)))
        result = split_long_paragraphs(text)
        self.assertEqual(paragraph_lengths(result), [61, 74])
        self.assertEqual(result.replace("\n\n", " "), text)

    def test_short_text_is_unchanged(self):
        text = " ".join([sentence(33)] * 3)
        self.assertEqual(split_long_paragraphs(text), text)

    def test_transition_opens_a_paragraph(self):
        text = " ".join([*[sentence(12)] * 5, sentence(12, "Sin embargo"), *[sentence(12)] * 6])
        self.assertIn("\n\nSin embargo", split_long_paragraphs(text))

    def test_only_dense_blocks_are_split(self):
        dense = " ".join([sentence(20)] * 8)
        items = "- Uno\n- Dos"
        result = split_long_paragraphs(f"{sentence(10)}\n\n{dense}\n\n{items}")
        self.assertEqual(paragraph_lengths(result), [10, 80, 80, 4])
        self.assertTrue(result.endswith(items))

    def test_long_list_item_and_abbreviations_are_kept(self):
        item = "- " + " ".join([sentence(20)] * 8)
        self.assertEqual(split_long_paragraphs(item), item)
        text = " ".join([sentence(59) + " Habla el Sr. Pérez hoy.", sentence(70)])
        self.assertNotIn("Sr.\n", split_long_paragraphs(text))


if __name__ == "__main__":
    unittest.main()
