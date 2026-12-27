#!/usr/bin/env python3
"""用小型亂序計數表比對模型搜尋與直接計算的平滑公式，不必下載權重。"""
import math
from pathlib import Path
from random import Random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CommitModel/worker"))
from lattice import CharacterContext


def reference(rows, total, gram):
    """每多看一個前文字，就把沒收錄的次數和後接字種數的兩倍分給較短的前文。"""
    counts = dict(rows)
    probability = (counts.get(gram & 0xffff, 0) + 0.1) / total
    for length in range(2, 5):
        key = gram & ((1 << (16 * length)) - 1)
        prefix = key >> 16
        if not prefix:
            break
        count = counts.get(prefix, 0)
        if not count:
            break
        followers = [value for other, value in rows if other >> 16 == prefix]
        shared = max(count - sum(followers), 0) + 2 * len(followers) + 1
        probability = (counts.get(key, 0) + shared * probability) / (sum(followers) + shared)
    return math.log(probability)


class CharacterContextTests(unittest.TestCase):
    def test_lookup(self):
        rng = Random(3105)
        grams = [1, 0xffff, (1 << 64) - 1]
        for _ in range(250):
            key = 0
            for _ in range(4):
                key = key << 16 | rng.randrange(1, 14)
                grams.append(key)
        rows = [(key, rng.randrange(1, 256)) for key in grams]
        rng.shuffle(rows)
        # 低 32 位相同但分組不同，包含數值邊界及大於 32 位的觀測量。
        rows.extend([(1, 2), (1, 7), (2, 255), (0x10002, 256), (0x100010002, 1 << 36),
                     (0x1000100010002, 254), (0xffff000000010002, 65536)])
        grams.extend(key for key, _ in rows[-6:])
        total = 100000
        counts = dict(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table"
            path.write_bytes(b"UCHGRAM1" + struct.pack("<Q", total) +
                             b"".join(struct.pack("<QQ", *row) for row in rows))
            context = CharacterContext(path)
        # 混合命中、缺字和不同階數的回退，確認重複鍵與上界。
        for gram in grams + [key ^ 0xff for key in grams]:
            self.assertEqual(context.count(gram), counts.get(gram, 0))
            self.assertEqual(context.log_probability(gram), reference(rows, total, gram))

    def test_missing_low_group(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sparse"
            path.write_bytes(b"UCHGRAM1" + struct.pack("<QQQ", 777, (1 << 32) + 1, 255))
            context = CharacterContext(path)
        self.assertEqual(context.count(1), 0)
        self.assertEqual(context.count((1 << 32) + 1), 255)
        self.assertEqual(context.count((2 << 32) + 1), 0)
        self.assertEqual(context.log_probability(1), math.log(0.1 / 777))


if __name__ == "__main__":
    unittest.main()
