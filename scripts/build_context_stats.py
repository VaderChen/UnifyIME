#!/usr/bin/env python3
"""由標註詞性的語料、辭典和字幕詞頻統計單字用法與詞形結合度。只替現有候選提供證據。"""
import argparse
from collections import Counter, defaultdict
import ctypes
import json
import lzma
import math
from pathlib import Path
import re

HAN = re.compile(r"[\u3400-\u9fff]+")
MOE_TAGS = {"名": "NOUN", "動": "VERB", "副": "ADV", "形": "ADJ", "介": "ADP",
            "代": "PRON", "連": "CCONJ", "綴": "PART", "助": "PART", "嘆": "INTJ"}
RESOURCES = Path(__file__).resolve().parents[1] / "src/unifyIME/Resources"


def readings_by_word(resources):
    readings = defaultdict(set)
    for name in ("common_map.tsv", "phrase_map.tsv"):
        with (resources / name).open(encoding="utf-8") as source:
            for line in source:
                reading, word, *_ = line.rstrip("\n").split("\t")
                if 1 <= len(word) <= 8:
                    readings[word].add(reading)
    return readings


def corrupted_subtitle(word, observed, written):
    # 字幕有部分 Big5 位元組被當成 GBK。只排除能往返、還原後有多次
    # 實例，且原字串的每個字都未在獨立語料出現的觀測。不可轉移次數。
    if any(c in observed for c in word):
        return False
    try:
        restored = word.encode("gbk").decode("big5")
        return (restored != word and restored.encode("big5").decode("gbk") == word
                and written[restored] >= 3)
    except UnicodeError:
        return False


def association_scores(frequencies, minimum, prior=1):
    total = Counter()
    for word, count in frequencies.items():
        for c in word:
            total[c] += count
    token_mass = sum(frequencies.values())
    char_mass = sum(total.values())
    scores = {}
    for w, n in frequencies.items():
        if 2 <= len(w) <= 8 and n >= minimum:
            association = math.log(n / token_mass) - sum(math.log(total[c] / char_mass) for c in w)
            bound = 500 * (len(w) - 1)
            scores[w] = round(max(-bound, min(bound, association * 120)) * n / (n + prior))
    return scores, total


def usage_evidence(spoken, examples, readings, titles, tags):
    compounds, total = association_scores(spoken, 8)
    # 只保存輸入法可用的詞形統計。計算背景機率時仍包含所有正常斷詞。
    compounds = {w: n for w, n in compounds.items() if w in readings}
    menu = {w: n for w, n in spoken.items() if len(w) == 1 or w in readings}
    # 例句與字幕各自計算結合度。只補足未見的詞，避免把兩種文本的斷詞率混用。
    # 辭典常為解釋一個詞而寫例句，以字幕的最低次數作為先驗，降低少量例句的影響。
    written, _ = association_scores(examples, 3, prior=8)
    scale = math.sqrt(sum(spoken.values()) / max(1, sum(examples.values())))
    for word, count in examples.items():
        if (count < 3 or word in spoken or len(readings.get(word, ())) != 1
                or (word not in titles and word not in tags) or "PROPN" in tags.get(word, {})):
            continue
        if len(word) > 1:
            if written.get(word, 0) <= 0:
                continue
            compounds[word] = written[word]
        # 兩份語料大小差距甚大。只按比例的平方根補足候選窗先驗。
        menu[word] = round(count * scale)
    return compounds, menu, total


def words(text):
    # 建表在 macOS 離線執行。使用系統 ICU 的繁中斷詞，位置單位為 UTF-16。
    icu = ctypes.CDLL("/usr/lib/libicucore.dylib")
    icu.ubrk_open.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_int)]
    icu.ubrk_open.restype = ctypes.c_void_p
    icu.ubrk_next.argtypes = icu.ubrk_close.argtypes = [ctypes.c_void_p]
    data = text.encode("utf-16-le")
    status = ctypes.c_int()
    iterator = icu.ubrk_open(1, b"zh_Hant", data, len(data) // 2, ctypes.byref(status))
    if not iterator or status.value > 0:
        raise RuntimeError(f"ICU 繁中斷詞失敗 {status.value}")
    start = 0
    try:
        while (end := icu.ubrk_next(iterator)) != -1:
            yield data[2 * start:2 * end].decode("utf-16-le")
            start = end
    finally:
        icu.ubrk_close(iterator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--treebank", required=True, type=Path)
    parser.add_argument("--moedict", required=True, type=Path)
    parser.add_argument("--subtitles", required=True, type=Path)
    parser.add_argument("--resources", type=Path, default=RESOURCES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    tags = defaultdict(Counter)
    sentences = []
    sentence = []
    for line in args.treebank.read_text().splitlines() + [""]:
        fields = line.split("\t")
        if len(fields) == 10 and fields[0].isdigit():
            word, tag = fields[1], fields[3]
            tags[word][tag] += 1
            sentence.append(word)
        elif not line and sentence:
            sentences.append(sentence)
            sentence = []
    labels = {w: v.most_common(1)[0][0] for w, v in tags.items()}
    texts = []
    example_texts = []
    titles = set()
    for entry in json.loads(lzma.decompress(args.moedict.read_bytes())):
        titles.add(entry["title"])
        seen_tags = Counter()
        for reading in entry.get("heteronyms", []):
            for definition in reading.get("definitions", []):
                texts.append(definition.get("def", ""))
                texts.extend(definition.get("example", []))
                example_texts.extend(definition.get("example", []))
                tag = MOE_TAGS.get(definition.get("type"))
                if tag:
                    seen_tags[tag] += 1
        if seen_tags:
            labels.setdefault(entry["title"], seen_tags.most_common(1)[0][0])

    right = defaultdict(Counter)
    freq = Counter()

    def collect(stream):
        prev = None
        for word in stream:
            if not HAN.fullmatch(word):
                prev = None
                continue
            freq[word] += 1
            if prev and len(prev) == 1 and word in labels:
                right[prev][labels[word]] += 1
            prev = word

    for sentence in sentences:
        collect(sentence)
    collect(words("\n".join(texts)))

    # 人工斷詞的訓練集提供單字夾在兩種詞性之間的實際次數。
    # 留下功能字之間的競爭，避免用不同讀音的詞形頻率直接決定首選。
    syntax_tags = {"PART", "ADV", "ADP", "SCONJ", "CCONJ", "AUX", "DET", "PRON"}
    contexts = Counter()
    local_roles = Counter()
    roles_without_right = Counter()
    for sentence in sentences:
        for before, word, after in zip(sentence, sentence[1:], sentence[2:]):
            if not all(HAN.fullmatch(v) for v in (before, word, after)):
                continue
            if len(word) == 1 and labels.get(word) in syntax_tags:
                contexts[word, labels[before], labels[after]] += 1
            local_roles[before, labels[word], labels[after]] += 1
            roles_without_right[before, labels[word]] += 1

    readings = readings_by_word(args.resources)
    observed = set("".join(freq))
    spoken = Counter()
    for line in args.subtitles.read_text().splitlines():
        word, count = line.rsplit(" ", 1)
        if HAN.fullmatch(word) and not corrupted_subtitle(word, observed, freq):
            spoken[word] += int(count)
    examples = Counter(w for w in words("\n".join(example_texts)) if HAN.fullmatch(w))
    compounds, menu, total = usage_evidence(spoken, examples, readings, titles, tags)

    tag_counts = Counter()
    for counts in right.values():
        tag_counts.update(counts)
    mass = sum(tag_counts.values()) + 0.5 * len(tag_counts)
    prior = {tag: (n + 0.5) / mass for tag, n in tag_counts.items()}

    def encode_right(word):
        counts = right.get(word, {})
        n = sum(counts.values())
        if n < 8:
            return ""
        # Jeffreys 平滑並向全體相鄰詞性分布收縮，輸出十倍自然對數比。
        return ",".join(f"{tag}:{round(10 * math.log((counts.get(tag, 0) + 16 * prob) / ((n + 16) * prob)))}"
                        for tag, prob in sorted(prior.items()))

    with args.output.open("w", encoding="utf-8") as out:
        for w in sorted(labels.keys() | total.keys()):
            if not HAN.fullmatch(w):
                continue
            if len(w) > 1:
                out.write(f"{w}\t{labels[w]}\n")
                continue
            # 估計該字單獨成詞相對於出現在詞內的機率。稀少觀測退回低先驗。
            independent = round(10 * math.log((spoken[w] + 1) / (total[w] + 1000)))
            out.write("\t".join([w, labels.get(w, ""), str(independent), str(freq[w]), encode_right(w)]) + "\n")
        for w, score in sorted(compounds.items()):
            out.write(f"+{w}\t{score}\n")
        for (word, before, after), n in sorted(contexts.items()):
            out.write(f"@{word}\t{before}\t{after}\t{n}\n")
        for word, n in sorted(menu.items()):
            if 1 <= len(word) <= 8:
                out.write(f"${word}\t{n}\n")
        for (before, role, after), n in sorted(local_roles.items()):
            if n >= 3:
                out.write(f"&{before}\t{role}\t{after}\t{n}\n")
        for (before, role), n in sorted(roles_without_right.items()):
            if n >= 3:
                out.write(f"&{before}\t{role}\t*\t{n}\n")



if __name__ == "__main__":
    main()
