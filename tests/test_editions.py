import unittest

from src.data import edition_key, tokenize


class EditionKeyTests(unittest.TestCase):
    def test_editions_of_short_headline(self):
        expected = edition_key(tokenize("금리 동결"))
        for title in ("금리 동결1보", "금리동결종합", "[종합] 금리·동결",
                      "속보금리 동결", "종합2보 금리 동결", "금리 동결 (2보)"):
            with self.subTest(title=title):
                self.assertEqual(edition_key(tokenize(title)), expected)

    def test_ordinary_words_are_preserved(self):
        for word in ("종합소득세", "종합우승", "가속보"):
            with self.subTest(word=word):
                self.assertEqual(edition_key(tokenize(word)), word)
