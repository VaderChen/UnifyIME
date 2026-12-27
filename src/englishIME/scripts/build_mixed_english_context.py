#!/usr/bin/env python3
"""統計繁體中文文章裡夾用的英文詞，供自動混打判斷英文範圍。

用法：build_mixed_english_context.py <輸出.tsv> <語料.jsonl.zst>...
語料為 agentlans/traditional-chinese（ODC-By 1.0）的 zstd 壓縮 JSONL 分片，每列一篇，內文在 text 欄位。
輸出每列為「小寫英文詞、出現的文章數」，依文章數遞減排列。
分開寫比合寫常見的詞（例如 qr code 與 qrcode）不列入合寫，讓混打保留兩個詞。
中間有大寫的詞（例如 AirPods）本來就是連寫的名稱，只要一篇就收錄，文章數最多記為 2。讀取時只用來認得名稱，
不計入總數。
"""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[A-Za-z]+")
PAIR = re.compile(r"(?=\b([A-Za-z]+) ([A-Za-z]+)\b)")
HAN = re.compile("[\u3400-\u9fff]")
# 網址、檔名、程式碼與產品編號中的片段不是獨立使用的英文詞。
BEFORE = set("0123456789_-./@#:&=?%+\\")
AFTER = set("0123456789_-/@:&=?%+\\")
MINIMUM_DOCUMENTS = 3
JOINED = re.compile("[a-z][A-Z]")


def words(text):
    """傳回夾在中文裡的英文詞，以及連寫的名稱。"""
    found = set()
    joined = set()
    for match in WORD.finditer(text):
        start, end = match.span()
        if not 2 <= end - start <= 16:
            continue
        if start and text[start - 1] in BEFORE or end < len(text) and text[end] in AFTER:
            continue
        # 前後六字內要有中文，排除整段英文。
        if HAN.search(text[max(0, start - 6):start]) or HAN.search(text[end:end + 6]):
            found.add(match.group().lower())
        if end - start >= 4 and JOINED.search(match.group()):
            joined.add(match.group().lower())
    return found, joined


def main():
    output, *shards = sys.argv[1:]
    documents = Counter()
    names = Counter()
    pairs = Counter()
    for shard in shards:
        with subprocess.Popen(["zstd", "-dc", shard], stdout=subprocess.PIPE) as process:
            for line in process.stdout:
                text = json.loads(line)["text"]
                found, joined = words(text)
                documents.update(found)
                names.update(joined)
                pairs.update({"".join(match.groups()).lower() for match in PAIR.finditer(text)})
        if process.returncode:
            raise SystemExit(f"無法解壓縮 {shard}")
    counts = {word: count for word, count in documents.items() if count >= MINIMUM_DOCUMENTS and pairs[word] < count}
    for word, count in names.items():
        if word not in counts and pairs[word] < count:
            counts[word] = min(count, MINIMUM_DOCUMENTS - 1)
    rows = sorted((-count, word) for word, count in counts.items())
    Path(output).write_text("".join(f"{word}\t{-count}\n" for count, word in rows))
    print(len(rows), "詞")


if __name__ == "__main__":
    main()
