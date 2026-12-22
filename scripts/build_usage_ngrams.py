#!/usr/bin/env python3
"""從既有繁中計數表建立離線字元條件機率和退回較短前文的成本。"""
import argparse
from bisect import bisect_left
import hashlib
import math
from pathlib import Path
import struct

SOURCE_SHA256 = "dd43d7d5c6bd5696fad2a44c7abe202ef61008133199af61a3e15345c3f209d5"
LIMIT = 0xA000
# 保留全部單字和雙字觀測。較長上下文每增加一字，最低觀察量加倍。
MINIMUM = (1, 2, 4, 8)


def cost(p):
    return max(0, min(255, round(-10 * math.log(p))))


def build(source):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256 or data[:8] != b"UCHGRAM1":
        raise ValueError("請使用正式版模型清單所列的 context_counts.bin")
    total, = struct.unpack_from("<Q", data, 8)
    counts = {}
    for key, n in struct.iter_unpack("<QQ", memoryview(data)[16:]):
        if n >= MINIMUM[(key.bit_length() - 1) // 16]:
            counts[key] = n

    def probability(key):
        p = (counts.get(key & 0xFFFF, 0) + 0.1) / total
        for mask in (0xFFFFFFFF, 0xFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
            group = key & mask
            prefix = group >> 16
            if not prefix:
                break
            n = counts.get(prefix, 0)
            if n:
                prior = 8 + 1.8 * math.sqrt(n)
                p = (counts.get(group, 0) + prior * p) / (n + prior)
        return p

    # 依前文集中排列，單字使用直接索引，二、三字前文只保留有後繼字者。
    unigram = bytearray(cost(probability(c)) for c in range(LIMIT))
    index = bytearray()
    rows = bytearray()
    keys = sorted(k for k in counts if k > 0xFFFF)
    # 每個二、三字前文也必定是已有的短 n-gram。每 64 筆以一個位元遮罩
    # 指示哪些詞組有後繼字，利用該位元前的 1 的個數查下階索引。
    masks = [0] * ((len(keys) + 63) // 64)
    pos = 0
    for prefix in list(range(LIMIT)) + sorted({k >> 16 for k in keys if k > 0xFFFFFFFF}):
        n = counts.get(prefix, 0)
        prior = 8 + 1.8 * math.sqrt(n)
        penalty = cost(prior / (n + prior))
        start = len(rows) // 3
        while pos < len(keys) and keys[pos] >> 16 == prefix:
            key = keys[pos]
            rows.extend(struct.pack("<HB", key & 0xFFFF, cost(probability(key))))
            pos += 1
        if prefix >= LIMIT:
            row = bisect_left(keys, prefix)
            if row == len(keys) or keys[row] != prefix:
                raise ValueError("缺少較短的前文")
            masks[row >> 6] |= 1 << (row & 63)
        index.extend(struct.pack("<I", start << 8 | penalty))
    assert pos == len(keys)
    index.extend(struct.pack("<I", len(keys) << 8))
    groups = 0
    offsets = bytearray()
    for mask in masks:
        offsets.extend(struct.pack("<IQ", groups, mask))
        groups += bin(mask).count("1")
    assert len(index) == (LIMIT + groups + 1) * 4
    header = struct.pack("<8sII", b"UTWGRAM2", groups, len(keys))
    return header + unigram + index + offsets + rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = build(args.source)
    args.output.write_bytes(table)
    print(f"{len(table):,} 位元組，SHA-256 {hashlib.sha256(table).hexdigest()}")
