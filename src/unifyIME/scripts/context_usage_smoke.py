#!/usr/bin/env python3
"""驗證字幕編碼、例句補分及正式字庫的交集。可直接在專案根目錄執行。"""
from collections import Counter
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from build_context_stats import RESOURCES, corrupted_subtitle, readings_by_word, usage_evidence
from build_usage_ngrams import LIMIT
from build_usage_pairs import polyphonic


class UsageTests(unittest.TestCase):
    def test_character_context(self):
        data = (RESOURCES / "usage_ngrams.bin").read_bytes()
        magic, groups, rows = struct.unpack_from("<8sII", data)
        self.assertEqual(magic, b"UTWGRAM2")
        index = 16 + LIMIT
        blocks = index + (LIMIT + groups + 1) * 4
        start = blocks + ((rows + 63) // 64) * 12
        self.assertEqual(len(data), start + 3 * rows)
        prefix_count = 0
        for base, mask in struct.iter_unpack("<IQ", memoryview(data)[blocks:start]):
            self.assertEqual(base, prefix_count)
            prefix_count += bin(mask).count("1")
        self.assertEqual(prefix_count, groups)
        previous = 0
        for (entry,) in struct.iter_unpack("<I", memoryview(data)[index:blocks]):
            end = entry >> 8
            if end < previous or end > rows:
                self.fail("前文索引超出資料範圍")
            last = 0
            for row in range(previous, end):
                char, = struct.unpack_from("<H", data, start + 3 * row)
                if not (last < char < LIMIT and (char == 1 or char >= 0x3400)):
                    self.fail("後繼字未依字碼排列或不是漢字與句界")
                last = char
            previous = end
        self.assertEqual(previous, rows)

    def test_usage_pairs(self):
        data = (RESOURCES / "usage_pairs.bin").read_bytes()
        self.assertEqual(data[:8], b"UTWPAIR2")
        count, = struct.unpack_from("<I", data, 8)
        self.assertEqual(list(struct.unpack_from(f"<{count}H", data, 12)), polyphonic(RESOURCES))
        rows = memoryview(data)[12 + count * 2:]
        self.assertTrue(rows)
        previous = 0
        for key, score in struct.iter_unpack("<IB", rows):
            self.assertGreater(key, previous)
            self.assertTrue(0x3400 <= key >> 16 <= 0x9fff and 0x3400 <= key & 0xffff <= 0x9fff)
            self.assertTrue(0 < score <= 160)
            previous = key

    def test_encoding(self):
        word = "是"
        damaged = word.encode("big5").decode("gbk")
        written = Counter({word: 3})
        self.assertTrue(corrupted_subtitle(damaged, {word}, written))
        self.assertFalse(corrupted_subtitle(damaged, {word, damaged}, written))
        self.assertFalse(corrupted_subtitle(damaged, {word}, Counter({word: 2})))
        self.assertFalse(corrupted_subtitle("𠮷", set(), written))

    def test_examples(self):
        examples = Counter({w: 6 for w in ("甲", "甲乙", "丙丁", "戊己", "庚辛", "壬癸", "子丑")})
        examples["寅卯"] = 2
        spoken = Counter({"庚辛": 20, "未收錄": 30})
        readings = {w: {"讀音"} for w in examples}
        readings["丙丁"].add("異讀")
        del readings["子丑"]
        titles = set(examples) - {"壬癸"}
        tags = {"戊己": Counter({"PROPN": 1})}
        compounds, menu, total = usage_evidence(spoken, examples, readings, titles, tags)
        self.assertEqual(set(menu), {"甲", "甲乙", "庚辛"})
        self.assertEqual(set(compounds), {"甲乙", "庚辛"})
        self.assertEqual(menu["庚辛"], spoken["庚辛"])
        self.assertEqual(total["未"], spoken["未收錄"])

    def test_packaged_words(self):
        readings = readings_by_word(RESOURCES)
        indexed = {"+": set(), "$": set()}
        with (RESOURCES / "context_usage.tsv").open(encoding="utf-8") as source:
            for line in source:
                if line[0] not in indexed:
                    continue
                word, value = line[1:].rstrip("\n").split("\t")
                if line[0] == "$":
                    self.assertGreater(int(value), 0)
                else:
                    self.assertLessEqual(abs(int(value)), 500 * (len(word) - 1))
                if len(word) > 1:
                    self.assertIn(word, readings)
                self.assertNotIn(word, indexed[line[0]])
                indexed[line[0]].add(word)
        self.assertTrue(indexed["+"])
        self.assertLessEqual(indexed["+"], indexed["$"])


if __name__ == "__main__":
    unittest.main()
