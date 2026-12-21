"""在既有注音詞庫中尋找合法候選路徑。"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
from heapq import nsmallest
import math
import re
import struct

import numpy as np

BOUNDARY = 1
HISTORY = 0xffffffffffff
PREFIX_MASKS = (0xffff, 0xffffffff, HISTORY)
HAN = re.compile(r'[\u3400-\u9fff]+')


def lexicon(resources):
    lex = defaultdict(dict)
    for name in ('phrase_map', 'common_map'):
        with (resources / f'{name}.tsv').open(encoding='utf-8') as table:
            for line in table:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 2 or not HAN.fullmatch(parts[1]):
                    continue
                lex[parts[0]].setdefault(parts[1], float(parts[2]) if len(parts) >= 3 else 0.)
    return lex


class CharacterContext:
    def __init__(self, path):
        with path.open('rb') as source:
            header = source.read(16)
            if len(header) != 16 or header[:8] != b'UCHGRAM1':
                raise ValueError('字元計數表格式無效')
            self.total, = struct.unpack('<Q', header[8:])
            pairs = np.fromfile(source, dtype='<u8').reshape(-1, 2)
        if not self.total or not len(pairs):
            raise ValueError('字元計數表為空')

        # 保留原始整數格式，避免為數百萬筆計數各自建立 Python 物件。
        # 每字 16 位元，由末字往前做穩定基數排序。重複鍵仍採用最後一筆。
        digits = pairs.view('<u2')[:, :4]
        order = np.argsort(digits[:, 0], kind='stable')
        for i in range(1, 4):
            order = order[np.argsort(digits[order, i], kind='stable')]
        self.keys = memoryview(pairs[order, 0])
        self.counts = memoryview(pairs[order, 1])
        stop = bisect_left(self.keys, 1 << 16)
        self.unigrams = [0.1 / self.total] * (1 << 16)
        for key, count in zip(self.keys[:stop], self.counts[:stop]):
            self.unigrams[key] = (count + 0.1) / self.total

    def count(self, key):
        i = bisect_right(self.keys, key) - 1
        return self.counts[i] if i >= 0 and self.keys[i] == key else 0

    @lru_cache(maxsize=16_384)
    def followers(self, prefix):
        count = self.count(prefix)
        if not count:
            return None
        prior = 8 + 1.8 * math.sqrt(count)
        base = prefix << 16
        start = bisect_left(self.keys, base)
        stop = bisect_right(self.keys, base | 0xffff, start)
        return base, start, stop, prior, count + prior

    @lru_cache(maxsize=8192)
    def transitions(self, history):
        # 相同前文的所有候選共用計數範圍與平滑係數。
        result = []
        for mask in PREFIX_MASKS:
            prefix = history & mask
            if not prefix:
                break
            entry = self.followers(prefix)
            if entry is not None:
                result.append(entry)
        return result

    @lru_cache(maxsize=131_072)
    def log_probability(self, gram):
        unigram = gram & 0xffff
        value = self.unigrams[unigram]
        for base, start, stop, prior, denominator in self.transitions(gram >> 16):
            key = base | unigram
            i = bisect_right(self.keys, key, start, stop) - 1
            count = self.counts[i] if i >= start and self.keys[i] == key else 0
            value = (count + prior * value) / denominator
        return math.log(value)


class LatticePaths:
    def __init__(self, context, dictionary, weight, width):
        self.log_probability = context.log_probability
        self.lex = dictionary
        self.weight = weight
        self.width = width

    def ranked(self, readings, posterior, limit):
        # 文字相同時只保留分數最高的分詞，避免同一候選佔滿前幾名。
        paths = [dict() for _ in range(len(readings) + 1)]
        paths[0][''] = (0.0, BOUNDARY)
        for start, paths_at_start in enumerate(paths[:-1]):
            if not paths_at_start:
                continue
            prefixes = nsmallest(self.width, paths_at_start.items(), key=lambda item: (-item[1][0], item[0]))
            combined = ''
            for end in range(start + 1, min(start + 8, len(readings)) + 1):
                combined += readings[end - 1]
                length = end - start
                lex = self.lex.get(combined, {})
                words = {word: weight for word, weight in lex.items() if len(word) == length}
                if length == 1:
                    for char in posterior[start]:
                        words.setdefault(char, 0)
                for rank, (word, frequency) in enumerate(words.items()):
                    if length == 1:
                        symbols = (ord(word),)
                        local = -0.8 * math.log1p(rank) + self.weight * posterior[start].get(word, -7.0)
                    else:
                        symbols = tuple(map(ord, word))
                        prior = min(2, 0.35 * math.log1p(frequency)) - 0.8
                        sound = sum(posterior[start + i].get(char, -7.0) for i, char in enumerate(word))
                        local = prior + self.weight * sound
                    if max(symbols) > 0xffff:
                        continue
                    for text, (prefix_score, history) in prefixes:
                        score = prefix_score + local
                        for symbol in symbols:
                            gram = history << 16 | symbol
                            score += self.log_probability(gram)
                            history = gram & HISTORY
                        composed = text + word
                        existing = paths[end].get(composed)
                        if existing is None or score > existing[0]:
                            paths[end][composed] = (score, history)
            paths_at_start.clear()
        final = [(text, value + self.log_probability(history << 16 | BOUNDARY))
                 for text, (value, history) in paths[-1].items()]
        return nsmallest(limit, final, key=lambda item: (-item[1], item[0]))


def legal_path(baseline, readings, posterior, dictionary):
    if len(baseline) != len(readings):
        return False
    reachable = [True] + [False] * len(readings)
    for start in range(len(readings)):
        if not reachable[start]:
            continue
        if baseline[start] in posterior[start]:
            reachable[start+1] = True
        combined = ''
        for end in range(start, min(len(readings), start+8)):
            combined += readings[end]
            if baseline[start:end+1] in dictionary.get(combined, {}):
                reachable[end+1] = True
    return reachable[-1]


class ExistingSpelling:
    def __init__(self, variants):
        self.variants = variants
        self.lengths = sorted({len(word) for word in variants})

    def equivalent(self, first, second):
        if len(first) != len(second):
            return False
        reachable = [True] + [False] * len(first)
        for start in range(len(first)):
            if not reachable[start]:
                continue
            if first[start] == second[start]:
                reachable[start+1] = True
            for length in self.lengths:
                end = start + length
                if end > len(first):
                    break
                a, b = first[start:end], second[start:end]
                if a != b and self.variants.get(a, a) == self.variants.get(b, b):
                    reachable[end] = True
        return reachable[-1]


class NativeSpellingProtection:
    """當獨立語料也支持現有詞形時，保留局部原生組字。"""

    def __init__(self, resources, dictionary, context):
        self.dictionary = dictionary
        self.context = context
        self.usage = {}
        with (resources / 'context_usage.tsv').open(encoding='utf-8') as source:
            for line in source:
                if line.startswith('$'):
                    word, count = line[1:].split('\t')
                    self.usage[word] = int(count)

    def contexts(self, index, left, selected, native):
        recent = left[-7:]
        prefix = next((part.group() for part in HAN.finditer(recent) if part.end() == len(recent)), '')
        selected, native = prefix + selected, prefix + native
        index += len(prefix)
        for width in (4, 3):
            observed = []
            for start in range(max(0, index - width + 1), min(index, len(native) - width) + 1):
                end = start + width
                counts = tuple(self.count(word[start:end]) for word in (selected, native))
                if sum(counts) >= 8:
                    observed.append(counts)
            if observed:
                return observed
        return []

    def count(self, word):
        return self.context.count(int.from_bytes(word.encode('utf-16-be'), 'big'))

    def preserve(self, left, readings, selected, native, lattice_top):
        if (len(selected) != len(native) or len(selected) != len(readings)
                or not HAN.fullmatch(selected) or not HAN.fullmatch(native)):
            return selected
        differences = [i for i, pair in enumerate(zip(selected, native)) if pair[0] != pair[1]]
        if len(differences) != 1:
            return selected
        index = differences[0]
        native_spans, selected_spans = {}, {}
        for start in range(max(0, index - 7), index + 1):
            for end in range(max(index + 1, start + 2), min(len(readings), start + 8) + 1):
                words = self.dictionary.get(''.join(readings[start:end]), {})
                if native[start:end] in words:
                    native_spans[start, end] = words[native[start:end]]
                if selected[start:end] in words:
                    selected_spans[start, end] = words[selected[start:end]]
        if not native_spans:
            return selected
        witnesses = self.contexts(index, left, selected, native)
        if witnesses:
            if (not selected_spans and native == lattice_top and max(native_spans.values()) >= 5
                    and all(new >= 8 and new + 1 >= 3 * (old + 1) for old, new in witnesses)):
                return native
            return selected

        if not selected_spans:
            for (start, end), weight in native_spans.items():
                if (end - start <= 4 and weight >= 256
                        and 3 * self.count(native[start:end]) >= max(96, 4 * (self.count(selected[start:end]) + 1))):
                    return native
            return selected

        # 缺少相鄰字串證據時，先要求同讀音詞形在通用語料中具相近的支持，再用繁中使用量判斷。
        longest_selected = max((end - start for start, end in selected_spans), default=0)
        for start, end in native_spans.keys() & selected_spans.keys():
            if not longest_selected <= end - start <= 4:
                continue
            native_word, selected_word = native[start:end], selected[start:end]
            least, most = sorted((self.count(native_word), self.count(selected_word)))
            if least < 32 or most * 4 > least * 5:
                continue
            familiar = self.usage.get(native_word, 0)
            proposed = self.usage.get(selected_word, 0)
            if familiar >= 32 and familiar + 1 >= 4 * (proposed + 1):
                return native
        return selected
