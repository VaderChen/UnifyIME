#!/usr/bin/env python3
"""移除繁中選字模型用不到的詞表列。保留列的量化數值不變，只讀取本機已下載的資料。"""
import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import unicodedata

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/unifyIME/CommitModel/worker'))
from lattice import Lexicon  # noqa: E402

ASCII_LIMIT = 25_000
EMBEDDING = 'language_model.model.embed_tokens.'


def digest(path):
    with path.open('rb') as contents:
        return file_digest(contents, 'sha256').hexdigest()


def is_han(char):
    return '\u3400' <= char <= '\u9fff' or ord(char) >= 0x20000


def usable(index, text, characters):
    """詞庫漢字的多字符號、所有單一漢字、標點、注音、位元組片段與常用英文。"""
    if '\ufffd' in text:
        return True
    if text.isascii():
        return index < ASCII_LIMIT
    if len(text) == 1 and is_han(text):
        return True
    return all(char in characters if is_han(char) else
               char.isascii() or unicodedata.category(char)[0] in 'PSZN'
               or '\u3100' <= char <= '\u312f' or '\uff00' <= char <= '\uffef' for char in text)


def select(data, decoded, characters):
    model = data['model']
    vocab, merges = model['vocab'], model['merges']
    names = {index: word for word, index in vocab.items()}
    parents = {}
    for a, b in merges:
        parents.setdefault(a + b, (a, b))
    kept = {word for index, word in names.items() if usable(index, decoded[index], characters)}
    # 位元組符號和合併時的中間符號也要保留，才能得到同樣的切分。
    kept.update(word for word in vocab if len(word) == 1)
    pending = list(kept)
    while pending:
        for part in parents.get(pending.pop(), ()):
            if part not in kept:
                kept.add(part)
                pending.append(part)
    special = {token['id'] for token in data['added_tokens']}
    order = sorted({vocab[word] for word in kept} | special)
    mapping = {old: new for new, old in enumerate(order)}
    model['vocab'] = {word: mapping[vocab[word]] for word in sorted(kept, key=vocab.get)}
    model['merges'] = [[a, b] for a, b in merges if a in kept and b in kept and a + b in kept]
    for token in data['added_tokens']:
        token['id'] = mapping[token['id']]
    return mapping


def remap_config(value, mapping, size):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == 'vocab_size':
                item = size
            elif key.endswith('_token_id') and isinstance(item, int):
                item = mapping.get(item)
            elif key.endswith('_token_id') and isinstance(item, list):
                item = [mapping[i] for i in item if i in mapping]
            else:
                item = remap_config(item, mapping, size)
            result[key] = item
        return result
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='原始 qwen35-tw-ime-08-mlx 目錄')
    parser.add_argument('destination', type=Path, help='新的模型目錄')
    args = parser.parse_args()
    source, model = args.model / 'tokenizer.json', args.destination
    dictionary = Lexicon(ROOT / 'src/unifyIME/Resources')
    characters = set().union(*dictionary.singles.values())
    original = Tokenizer.from_file(str(source))
    size = max(original.get_vocab().values()) + 1
    decoded = original.decode_batch([[i] for i in range(size)], skip_special_tokens=False)
    data = json.loads(source.read_text())
    mapping = select(data, decoded, characters)

    model.mkdir(parents=True, exist_ok=False)
    (model / 'tokenizer.json').write_text(json.dumps(data, ensure_ascii=False))
    shutil.copyfile(args.model / 'tokenizer_config.json', model / 'tokenizer_config.json')
    weights, metadata = mx.load(str(args.model / 'model.safetensors'), return_metadata=True)
    rows = mx.array(np.fromiter(mapping, dtype=np.uint32))
    for part in ('weight', 'scales', 'biases'):
        weights[EMBEDDING + part] = weights[EMBEDDING + part][rows]
    mx.eval(*weights.values())
    mx.save_safetensors(str(model / 'model.safetensors'), weights, metadata=metadata)
    index = json.loads((args.model / 'model.safetensors.index.json').read_text())
    index['metadata']['total_size'] = sum(value.nbytes for value in weights.values())
    (model / 'model.safetensors.index.json').write_text(json.dumps(index, indent=4))
    config = remap_config(json.loads((args.model / 'config.json').read_text()), mapping, len(mapping))
    (model / 'config.json').write_text(json.dumps(config, indent=4))

    record = {'original': {name: digest(args.model / name) for name in ('model.safetensors', 'tokenizer.json')},
              'files': {name: digest(model / name) for name in ('model.safetensors', 'tokenizer.json')},
              'original_vocabulary': size, 'vocabulary': len(mapping), 'ascii_limit': ASCII_LIMIT,
              'mlx': version('mlx')}
    (model / 'compaction.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'詞表 {size:,} → {len(mapping):,}')


if __name__ == '__main__':
    main()
