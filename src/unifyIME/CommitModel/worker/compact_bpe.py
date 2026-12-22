"""保留原始分詞規則，以緊湊的整數索引合併相鄰符號。"""
from array import array
from bisect import bisect_left
from functools import lru_cache
from heapq import heappush, heappop
import json
import mmap
import re

import numpy as np
from tokenizers import Tokenizer


_PAIR_SEPARATOR = re.compile(rb'\]\s*,\s*(?=\[)')
_CHUNK_SIZE = 256 * 1024


def _merge_batches(raw, start, stop):
    # 只在完整的相鄰詞對間分批。縮排、空白和換行形式不影響邊界。
    while start < stop:
        match = _PAIR_SEPARATOR.search(raw, start + _CHUNK_SIZE, stop)
        end = match.start() + 1 if match else stop
        yield from json.loads(b'[' + raw[start:end] + b']')
        start = match.end() if match else stop


def _pack(data, pairs):
    vocab = data['model']['vocab']
    keys, values = array('Q'), array('Q')
    for a, b in pairs:
        keys.append(vocab[a] << 32 | vocab[b])
        values.append(len(values) << 32 | vocab[a + b])
    return data, np.frombuffer(keys, np.uint64), np.frombuffer(values, np.uint64)


def read_index(path):
    # 正式權重將合併表放在模型末端，分批解碼可避免同時保留數十萬個字串串列。
    with path.open('rb') as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        match = re.search(rb'"merges"\s*:\s*\[', raw)
        if match is None:
            raise ValueError('分詞模型缺少合併表')
        start, stop = match.end(), raw.rfind(b']')
        try:
            data = json.loads(raw[:start] + raw[stop:])
            # 合併表後還有其他陣列時，截短的 JSON 有時仍可解析，但詞彙已被截掉。
            if 'vocab' in data.get('model', {}):
                return _pack(data, _merge_batches(raw, start, stop))
        except json.JSONDecodeError:
            pass
        # 欄位順序不同或符號內容剛好與分隔符相同，交由完整 JSON 解析器處理。
        data = json.loads(raw[:])
        return _pack(data, data['model'].pop('merges'))


class CompactBPE:
    """交由原生分詞器正規化、辨識特殊符號與切分字界，僅替換 BPE 索引。"""

    def __init__(self, path):
        self.name_or_path = str(path.parent)
        data, keys, values = read_index(path)
        model = data['model']
        if (model['type'] != 'BPE' or model.get('dropout') or model.get('ignore_merges')
                or model.get('continuing_subword_prefix') or model.get('end_of_word_suffix')):
            raise ValueError('不支援的分詞模型')
        vocab = model.pop('vocab')
        order = np.argsort(keys)
        self.keys = memoryview(keys[order])
        self.values = memoryview(values[order])
        # 原生分詞器只需最小符號、位元組後備字元與特殊符號。
        special = {token['content']: token['id'] for token in data['added_tokens']}
        vocab.update(special)
        base = [word for word in vocab if len(word) == 1 or word in special
                or word == model['unk_token'] or (model['byte_fallback'] and re.fullmatch(r'<0x[0-9A-F]{2}>', word))]
        model['vocab'] = {word: i for i, word in enumerate(base)}
        model['merges'] = []
        for token in data['added_tokens']:
            token['id'] = model['vocab'][token['content']]
        self.base = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        self.original = [vocab[word] for word in base]
        self.special = special

    def roundtrip(self, text):
        # 合併只串接相鄰符號，解碼檢查可沿用合併前的符號。
        return self.base.decode(self.base.encode(text, add_special_tokens=False).ids)

    @lru_cache(maxsize=32768)
    def lookup(self, key):
        i = bisect_left(self.keys, key)
        if i < len(self.keys) and self.keys[i] == key:
            return self.values[i]
        return None

    @lru_cache(maxsize=128)
    def encode(self, text):
        raw = self.base.encode(text, add_special_tokens=False)
        ids = [self.original[i] for i in raw.ids]
        spans, words = raw.offsets, raw.word_ids
        n = len(ids)
        if n < 2:
            return ids, spans
        following = list(range(1, n + 1))
        previous = list(range(-1, n - 1))
        queue = []

        def offer(i):
            j = following[i]
            if j < n and words[i] == words[j]:
                key = ids[i] << 32 | ids[j]
                value = self.lookup(key)
                if value is not None:
                    heappush(queue, (value, i, key))

        for i in range(n - 1):
            offer(i)
        # 依原合併順序與左側位置決定優先度，略過鄰字已被其他規則合併的舊項。
        while queue:
            value, i, key = heappop(queue)
            j = following[i]
            if j >= n or key != ids[i] << 32 | ids[j]:
                continue
            ids[i] = value & 0xffffffff
            spans[i] = spans[i][0], spans[j][1]
            k = following[j]
            following[i], following[j] = k, n
            if k < n:
                previous[k] = i
            if previous[i] >= 0:
                offer(previous[i])
            offer(i)
        output, offsets = [], []
        i = 0
        while i < n:
            output.append(ids[i])
            offsets.append(spans[i])
            i = following[i]
        return output, offsets

    def __call__(self, texts, add_special_tokens=False, return_offsets_mapping=False):
        if add_special_tokens:
            raise ValueError('選字模型不支援自動加入特殊符號')
        if isinstance(texts, str):
            ids, offsets = self.encode(texts)
        else:
            ids, offsets = zip(*(self.encode(text) for text in texts))
        result = {'input_ids': ids}
        if return_offsets_mapping:
            result['offset_mapping'] = offsets
        return result
