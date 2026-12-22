"""在既有注音詞庫中尋找合法候選路徑。"""
from array import array
from bisect import bisect_left, bisect_right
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


class Lexicon:
    """以雜湊索引找到原始詞列，仍逐一比對注音以處理碰撞及維持候選順序。"""

    def __init__(self, resources):
        self.data = b''.join((resources / f'{name}.tsv').read_bytes().rstrip(b'\n') + b'\n'
                             for name in ('phrase_map', 'common_map'))
        self.singles = {}
        entries = np.fromiter(self._offsets(), dtype=[('hash', np.int64), ('offset', np.uint32)])
        order = np.argsort(entries['hash'], kind='stable')
        self.hashes = memoryview(entries['hash'][order])
        self.offsets = memoryview(entries['offset'][order])

    def _offsets(self):
        start = 0
        while start < len(self.data):
            end = self.data.index(b'\n', start)
            parts = self.data[start:end].split(b'\t')
            if len(parts) >= 2:
                if len(parts[1]) == 3:
                    word = parts[1].decode()
                    if HAN.fullmatch(word):
                        self.singles.setdefault(parts[0].decode(), set()).add(word)
                yield hash(parts[0]), start
            start = end + 1

    @lru_cache(maxsize=4096)
    def _lookup(self, reading):
        encoded = reading.encode()
        key = hash(encoded)
        start = bisect_left(self.hashes, key)
        found = {}
        for i in range(start, bisect_right(self.hashes, key, start)):
            offset = self.offsets[i]
            parts = self.data[offset:self.data.index(b'\n', offset)].split(b'\t')
            if parts[0] == encoded:
                word = parts[1].decode()
                if HAN.fullmatch(word):
                    found.setdefault(word, float(parts[2]) if len(parts) >= 3 else 0.)
        return found

    def get(self, reading, default=None):
        return self._lookup(reading) or default


lexicon = Lexicon


class CharacterContext:
    def __init__(self, path):
        with path.open('rb') as source:
            header = source.read(16)
            if len(header) != 16 or header[:8] != b'UCHGRAM1':
                raise ValueError('字元計數表格式無效')
            self.total, = struct.unpack('<Q', header[8:])
            if path.stat().st_size <= 16:
                raise ValueError('字元計數表為空')
            pairs = np.memmap(source, mode='r', dtype='<u8', offset=16).reshape(-1, 2)
        if not self.total or not len(pairs):
            raise ValueError('字元計數表為空')

        # 保留原始整數格式，避免為數百萬筆計數各自建立 Python 物件。
        # 每字 16 位元，由末字往前做穩定基數排序。重複鍵仍採用最後一筆。
        digits = pairs.view('<u2')[:, :4]
        order = np.argsort(digits[:, 0], kind='stable')
        for i in range(1, 4):
            order = order[np.argsort(digits[order, i], kind='stable')]
        # 四字鍵的前兩字大量重複。以高 32 位元分組保存一次，組內只留低 32 位元。
        halves = pairs.view('<u4')
        high = halves[order, 1]
        starts = np.concatenate(([0], np.flatnonzero(high[1:] != high[:-1]) + 1))
        self.groups = memoryview(high[starts])
        self.offsets = memoryview(np.append(starts, len(order)).astype(np.uint32))
        self.keys = memoryview(halves[order, 0])
        # 99% 以上的觀測次數小於 255。以 255 標記另存的完整計數，不截斷高頻字。
        counts = pairs[order, 1]
        self.large_counts = {int(i): int(counts[i]) for i in np.flatnonzero(counts >= 255)}
        self.counts = memoryview(np.minimum(counts, 255).astype(np.uint8))
        start, stop = self.group_range(0)
        stop = bisect_left(self.keys, 1 << 16, start, stop)
        self.unigrams = [0.1 / self.total] * (1 << 16)
        for i in range(start, stop):
            self.unigrams[self.keys[i]] = (self.count_at(i) + 0.1) / self.total

    def count_at(self, index):
        value = self.counts[index]
        return self.large_counts[index] if value == 255 else value

    def group_range(self, high):
        if high == 0 and self.groups[0] == 0:
            return 0, self.offsets[1]
        group = bisect_left(self.groups, high)
        if group == len(self.groups) or self.groups[group] != high:
            return 0, 0
        return self.offsets[group], self.offsets[group + 1]

    def count(self, key):
        start, stop = self.group_range(key >> 32)
        low = key & 0xffffffff
        i = bisect_right(self.keys, low, start, stop) - 1
        return self.count_at(i) if i >= start and self.keys[i] == low else 0

    @lru_cache(maxsize=8192)
    def followers(self, prefix):
        count = self.count(prefix)
        if not count:
            return None
        prior = 8 + 1.8 * math.sqrt(count)
        start, stop = self.group_range(prefix >> 16)
        base = (prefix & 0xffff) << 16
        start = bisect_left(self.keys, base, start, stop)
        stop = bisect_right(self.keys, base | 0xffff, start, stop)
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

    @lru_cache(maxsize=32_768)
    def log_probability(self, gram):
        unigram = gram & 0xffff
        value = self.unigrams[unigram]
        for base, start, stop, prior, denominator in self.transitions(gram >> 16):
            key = base | unigram
            i = bisect_right(self.keys, key, start, stop) - 1
            count = self.count_at(i) if i >= start and self.keys[i] == key else 0
            value = (count + prior * value) / denominator
        return math.log(value)


def compatible(word, phones, singles):
    """排除只有另一種音節切分才合法的新詞，保留缺少逐字讀音的詞典異讀。"""
    if len(word) != len(phones):
        return False
    if len(phones) <= 1 or all(c in singles.get(p, ()) for c, p in zip(word, phones)):
        return True
    # 合併鍵仍可能是詞典中的專屬詞音。只在另一個完整切法逐字命中時拒絕。
    # 注音每個音節至多聲母、介音、韻母與聲調各一符號。
    key = ''.join(phones)
    positions = {0}
    for i, char in enumerate(word):
        remaining = len(word) - i - 1
        positions = {j for start in positions
                     for j in range(max(start + 1, len(key) - 4 * remaining),
                                    min(start + 4, len(key) - remaining) + 1)
                     if char in singles.get(key[start:j], ())}
        if not positions:
            return True
    return len(key) not in positions


class LatticePaths:
    def __init__(self, context, dictionary, weight, width):
        self.log_probability = context.log_probability
        self.lex = dictionary
        self.weight = weight
        self.width = width

    def ranked(self, readings, posterior, limit, native=''):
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
                words = {word: weight for word, weight in lex.items()
                         if len(word) == length and (length == 1 or word == native[start:end]
                         or compatible(word, readings[start:end], self.lex.singles))}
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


class WordContext:
    """只有一種同讀音改法獲得跨詞統計支持時才調整。"""

    def __init__(self, dictionary, context, naer, variants):
        self.lexicon = dictionary
        self.context = context
        self.aliases = naer['unambiguous_variants']
        self.variants = variants
        self.common = array('Q', sorted(self.pack(w) for w in naer['frequencies']
                                        if 2 <= len(w) <= 3 and max(map(ord, w)) < 65536))

    @staticmethod
    def pack(text):
        return int.from_bytes(text.encode('utf-16-be'), 'big')

    @lru_cache(maxsize=4096)
    def count(self, text):
        return self.context.count(self.pack(text))

    @staticmethod
    def stronger(old, new):
        return new >= 4 and new + 1 >= 4 * (old + 1)

    def supported(self, text, start, end, word, known):
        original = text[start:end]
        if self.aliases.get(original, original) == self.aliases.get(word, word):
            return False
        key = self.pack(word)
        idx = bisect_left(self.common, key)
        if idx == len(self.common) or self.common[idx] != key or self.count(word) < 4:
            return False
        # 保護異體與高頻單字，避免句內常見的搭配推翻原有語意。
        for x, y in zip(original, word):
            if x == y:
                continue
            if y in self.variants.get(x, ()) or x in self.variants.get(y, ()):
                return False
            if 1000 * max(self.count(x), self.count(y)) >= self.context.total:
                return False
        candidate = text[:start] + word + text[end:]
        # 已成詞時要求涵蓋完整候選的四字搭配。任一視窗支持原文就放棄。
        short = long = False
        for width in (3, 4):
            for i in range(max(0, start - width + 1), min(end, len(text) - width + 1)):
                j = i + width
                if start <= i and j <= end:
                    continue
                a, b = text[i:j], candidate[i:j]
                if a == b:
                    continue
                old, new = self.count(a), self.count(b)
                if old and old >= new:
                    return False
                if self.stronger(old, new):
                    short = True
                    if i <= start and end <= j and width == 4:
                        long = True
        return long or (short and not known and self.stronger(self.count(original), self.count(word)))

    def select(self, text, phones, protected=()):
        n = len(text)
        if n < 3 or n != len(phones) or not HAN.fullmatch(text):
            return text
        # 先記下現有完整詞的內部位置，避免切開既有詞。
        boundaries = set()
        spans = []
        for start in range(n):
            for end in range(start + 2, min(n, start + 8) + 1):
                options = self.lexicon.get(''.join(phones[start:end]))
                if not options:
                    continue
                known = text[start:end] in options
                if known:
                    boundaries.update(range(start + 1, end))
                if end - start <= 3 and len(options) > int(known):
                    spans.append((start, end, known, options))
        choice = None
        for start, end, known, options in spans:
            if start in boundaries or end in boundaries:
                continue
            for word in options:
                if len(word) != end - start or word == text[start:end]:
                    continue
                if any(i in protected or text[i] not in self.lexicon.singles.get(phones[i], ())
                       for i in range(start, end) if text[i] != word[i - start]):
                    continue
                if (self.supported(text, start, end, word, known)
                        and compatible(word, phones[start:end], self.lexicon.singles)):
                    if choice is not None:
                        return text
                    choice = text[:start] + word + text[end:]
        return choice or text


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
