#!/usr/bin/env python3
"""從已發布的繁中字元統計抽取常見相鄰字，只輸出排序證據。"""
import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import struct


SOURCE_SHA256 = "dd43d7d5c6bd5696fad2a44c7abe202ef61008133199af61a3e15345c3f209d5"
MIN_COUNT = 24


def polyphonic(resources):
    readings = defaultdict(set)
    for name in ("common_map.tsv", "phrase_map.tsv"):
        with (resources / name).open(encoding="utf-8") as entries:
            for line in entries:
                reading, word, *_ = line.rstrip("\r\n").split("\t")
                if len(word) == 1 and 0x3400 <= ord(word) <= 0x9fff:
                    readings[ord(word)].add(reading)
    return sorted(key for key, values in readings.items() if len(values) > 1)


def build(source, resources):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256 or data[:8] != b"UCHGRAM1":
        raise ValueError("請使用正式版模型清單所列的 context_counts.bin")
    pairs = []
    for key, count in struct.iter_unpack("<QQ", memoryview(data)[16:]):
        if count < MIN_COUNT or not 0x3400 <= key >> 16 <= 0x9fff or not 0x3400 <= key & 0xffff <= 0x9fff:
            continue
        # 減去最低觀察量的對數，讓未收錄與剛達門檻的字對分數連續。
        score = min(160, round(32 * math.log(count / MIN_COUNT)))
        if score:
            pairs.append((key, score))
    # 字面統計沒有聲調資訊，不能用其他讀音的總次數提升多音字。
    ambiguous = polyphonic(resources)
    output = bytearray(b"UTWPAIR2")
    output.extend(struct.pack("<I", len(ambiguous)))
    for char in ambiguous:
        output.extend(struct.pack("<H", char))
    for key, score in sorted(pairs):
        output.extend(struct.pack("<IB", key, score))
    return output, len(pairs), len(ambiguous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    parser_root = Path(__file__).resolve().parents[1]
    result, count, excluded = build(args.source, parser_root / "src/unifyIME/Resources")
    args.output.write_bytes(result)
    print(f"共 {count:,} 筆相鄰字統計，排除 {excluded:,} 個多音字加分，SHA-256 {hashlib.sha256(result).hexdigest()}")
