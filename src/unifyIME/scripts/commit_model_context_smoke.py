#!/usr/bin/env python3
"""用小型亂序計數表比對模型搜尋與原始平滑公式，不必下載權重。"""
import math
from pathlib import Path
from random import Random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CommitModel/worker"))
from lattice import CharacterContext


def reference(counts, total, gram):
    probability = (counts.get(gram & 0xffff, 0) + 0.1) / total
    for length in range(2, 5):
        key = gram & ((1 << (16 * length)) - 1)
        prefix = key >> 16
        if not prefix:
            break
        count = counts.get(prefix, 0)
        if count:
            prior = 8 + 1.8 * math.sqrt(count)
            probability = (counts.get(key, 0) + prior * probability) / (count + prior)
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
        rows.extend([(1, 2), (1, 7)])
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
            self.assertEqual(context.log_probability(gram), reference(counts, total, gram))


if __name__ == "__main__":
    unittest.main()
