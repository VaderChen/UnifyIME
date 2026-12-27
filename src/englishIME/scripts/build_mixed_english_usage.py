#!/usr/bin/env python3
"""由 wordfreq 英文詞頻建置自動混打所用的拼字證據，保留來源與授權。"""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

# 使用上游發行的 MessagePack 解碼器；相同資料可在含 pip 的離線系統重建。
try:
    import msgpack
except ImportError:
    from pip._vendor import msgpack

SOURCE = "https://raw.githubusercontent.com/rspeer/wordfreq/372f6dbb3bd2ad4b675a3b18b94d44d0dd5fea8b/wordfreq/data/large_en.msgpack.gz"
SHA256 = "dffae8066b78dce0a6667cf5f58e567054f902674667090a7ac8a8a44628b05c"


def include(word, frequency, frequencies, aliases):
    if not (word.isascii() and word.isalpha() and word.islower() and len(word) >= 2):
        return False
    # 詞庫辨識為別名的拼字，有第二份語料獨立使用時亦保留字面輸入的可能性。
    if word in aliases and frequency >= 250:
        return True
    if len(word) == 2:
        return frequency >= 400
    if len(word) == 3:
        # 無母音的三字母序列亦可能是逐字母拼讀的縮寫。
        return frequency >= (220 if not any(c in "aeiouy" for c in word) else 300)
    if len(word) == 4:
        return frequency >= 300
    if frequency >= 250:
        return True
    # 長派生詞即使使用量少，仍須見於語料，且有足夠常見的詞幹。
    if len(word) >= 6:
        for suffix in ("ness", "less", "able", "ible", "ive", "ism", "ist", "ity", "ic", "ly"):
            if word.endswith(suffix):
                stem = word[:-len(suffix)]
                if len(stem) >= 4 and max(frequencies.get(stem, 0), frequencies.get(stem + "e", 0)) >= 400:
                    return True
    return False


def is_joined_name(word, frequency, included, phrases):
    """由已收錄的詞連成、較少見的詞和名稱，例如 otterbox 和 imovie。沒有收錄時會被拆成幾個詞，
    或把第一個字母當成注音。詞庫裡分開寫的詞組不收。"""
    if not (frequency >= 150 and 5 <= len(word) <= 16 and word.isascii() and word.isalpha() and word.islower()):
        return False
    return word not in phrases and (word[1:] in included or any(
        word[:i] in included and word[i:] in included for i in range(3, len(word) - 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="wordfreq v3.0.2 的 large_en.msgpack.gz")
    parser.add_argument("output", type=Path)
    resources = Path(__file__).resolve().parents[1] / "Resources"
    parser.add_argument("--lexicon", type=Path, default=resources / "english_words.tsv")
    parser.add_argument("--context", type=Path, default=resources / "mixed_english_context.tsv",
                        help="build_mixed_english_context.py 的輸出，須先建好")
    args = parser.parse_args()
    source = args.source.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        parser.error("來源檔的 SHA-256 與 wordfreq v3.0.2 不符")
    header, *buckets = msgpack.unpackb(gzip.decompress(source), raw=False)
    if header != {"format": "cB", "version": 1}:
        parser.error("無法辨識上游詞頻格式")
    lexicon = args.lexicon.read_bytes()
    aliases = set()
    phrases = set()
    for line in lexicon.decode("utf-8").splitlines():
        fields = line.split("\t", 2)
        if len(fields) == 3 and fields[0] != fields[1].lower():
            aliases.add(fields[0])
        if len(fields) >= 2 and re.search("[ -]", fields[1]):
            phrases.add(re.sub("[^a-z]", "", fields[1].lower()))
    freq = {word: 900 - i for i, bucket in enumerate(buckets) for word in bucket}
    words = {word for word, frequency in freq.items() if include(word, frequency, freq, aliases)}
    context = args.context.read_bytes()
    # 未滿三篇的列是連寫的名稱，不當作組成名稱的詞。
    known = words | {word for word, count in (line.split("\t") for line in context.decode("utf-8").splitlines())
                     if int(count) >= 3}
    words |= {word for word, frequency in freq.items() if is_joined_name(word, frequency, known, phrases)}
    groups = {str(900 - i): sorted(words.intersection(bucket)) for i, bucket in enumerate(buckets)}
    data = {
        "format": 1,
        "source": SOURCE,
        "source_sha256": SHA256,
        "lexicon_sha256": hashlib.sha256(lexicon).hexdigest(),
        "context_sha256": hashlib.sha256(context).hexdigest(),
        "attribution": "Robyn Speer et al., wordfreq v3.0.2 (2022), doi:10.5281/zenodo.7199437",
        "credits": "https://github.com/rspeer/wordfreq/blob/v3.0.2/README.md#license",
        "license": "https://creativecommons.org/licenses/by-sa/4.0/",
        "changes": "Filtered ASCII spellings by length, attested frequency, derivational support and composition from included words; frequencies expressed as 100 times Zipf.",
        "frequencies": {k: v for k, v in groups.items() if v},
    }
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
