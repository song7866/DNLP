import unittest
from unittest.mock import patch

from src.data import ROOT, edition_key, load_json, prepare_splits, tokenize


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

    def test_verified_rewrite_keeps_only_official_test_record(self):
        def record(aid, title, label):
            return {"guid": aid, "title": title, "label": label, "date": "2017.04.14",
                    "url": f"https://sports.news.naver.com/news.nhn?oid=001&aid={aid}"}

        first = record("0009187574", "北축구 한광성 伊세리아A 칼리아리와 정식 계약…2022년까지", "정치")
        update = record("0009187577", "北축구 한광성 伊세리에A 칼리아리와 정식 계약…2022년...", "스포츠")
        others = [record(str(i), title, "스포츠") for i, title in enumerate(
            ["야구 개막", "테니스 결승", "농구 대표팀", "양궁 선수권"])]
        config = load_json(ROOT / "config.json")
        config["cv_folds_for_validation"] = 2
        with patch("src.data.load_source", side_effect=[[first], [update, *others]]):
            splits, audit = prepare_splits(config)
        self.assertEqual([(r["guid"], r["gold"]) for r in splits["test"]], [(first["guid"], "정치")])
        self.assertEqual({r["guid"] for r in splits["train"] + splits["validation"]},
                         {r["guid"] for r in others})
        self.assertEqual(audit["removed"]["train_overlaps_official_dev_family"], 1)
