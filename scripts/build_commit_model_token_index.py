#!/usr/bin/env python3
"""建立在注音詞庫限制下可供搜尋的繁中模型 token 索引。"""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re

from transformers import AutoTokenizer


HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U0002fa1f]{1,4}")


def build_index(model, output):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    ids = sorted(set(tokenizer.get_vocab().values()))
    phrases = defaultdict(dict)
    for start in range(0, len(ids), 2048):
        batch = ids[start:start + 2048]
        decoded = tokenizer.batch_decode([[index] for index in batch], skip_special_tokens=False)
        pairs = [(index, word) for index, word in zip(batch, decoded) if HAN.fullmatch(word)]
        if not pairs:
            continue
        encoded = tokenizer([word for _, word in pairs], add_special_tokens=False)["input_ids"]
        for (index, word), tokens in zip(pairs, encoded):
            if tokens == [index]:
                phrases[word[0]].setdefault(word, index)
    with (model / "tokenizer.json").open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    (output / "index.json").write_text(json.dumps(phrases, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"tokenizer_sha256": digest}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_index(args.model, args.output)
