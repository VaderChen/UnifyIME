"""在既有注音詞庫中尋找合法候選路徑。"""
from bisect import bisect_left, bisect_right
from functools import lru_cache
from heapq import nsmallest
from itertools import product
import math
import mmap
import re
import struct
import zlib

import numpy as np

BOUNDARY = 1
HISTORY = 0xffffffffffff
MISSING = -7.0  # 後驗未列出的字
PREFIX_MASKS = (0xffff, 0xffffffff, HISTORY)
HAN = re.compile(r'[\u3400-\u9fff]+')
TONES = 'ˊˇˋ˙'
TONE_SET = frozenset(TONES)
ANY = '?'  # 接在音節之後，代表聲調未知


def matches(pattern, reading):
    """pattern 中的 ANY 代表該處可以有任何聲調或沒有聲調。"""
    position = 0
    for symbol in pattern:
        if symbol == ANY:
            position += reading[position:position + 1] in TONE_SET
        elif reading[position:position + 1] == symbol:
            position += 1
        else:
            return False
    return position == len(reading)


def loosen(reading):
    """沒打聲調的音節可能是第一聲，也可能是省略了聲調。"""
    return reading if reading[-1] in TONES else reading + ANY


class Lexicon:
    """以雜湊索引找到原始詞列，仍逐一比對注音以處理碰撞及維持候選順序。"""

    def __init__(self, resources):
        self.data = b''.join((resources / f'{name}.tsv').read_bytes().rstrip(b'\n') + b'\n'
                             for name in ('phrase_map', 'common_map'))
        self.singles = {}
        entries = np.fromiter(self._offsets(), dtype=[('hash', np.int64), ('toneless', np.int64),
                                                      ('offset', np.uint32)])
        self.exact, self.toneless = (self._index(entries, name) for name in ('hash', 'toneless'))
        for reading, words in list(self.singles.items()):
            self.singles.setdefault(reading.rstrip(TONES) + ANY, set()).update(words)

    @staticmethod
    def _index(entries, name):
        order = np.argsort(entries[name], kind='stable')
        return memoryview(entries[name][order]), memoryview(entries['offset'][order])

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
                yield hash(parts[0]), hash(self._toneless(parts[0])), start
            start = end + 1

    @staticmethod
    def _toneless(reading):
        for mark in TONES + ANY:
            reading = reading.replace(mark.encode(), b'')
        return reading

    @lru_cache(maxsize=4096)
    def _lookup(self, reading):
        encoded = reading.encode()
        loose = ANY in reading
        if loose:
            encoded = self._toneless(encoded)
        hashes, offsets = self.toneless if loose else self.exact
        key = hash(encoded)
        start = bisect_left(hashes, key)
        found = {}
        for i in range(start, bisect_right(hashes, key, start)):
            offset = offsets[i]
            parts = self.data[offset:self.data.index(b'\n', offset)].split(b'\t')
            if matches(reading, parts[0].decode()) if loose else parts[0] == encoded:
                word = parts[1].decode()
                if HAN.fullmatch(word):
                    found.setdefault(word, float(parts[2]) if len(parts) >= 3 else 0.)
        return found

    @lru_cache(maxsize=1024)
    def ranks(self, reading):
        """傳回單字在詞庫中的順位。聲調未知時，取各聲調中最前的順位。"""
        ranks = {}
        for tone in ('', *TONES) if reading[-1] == ANY else [None]:
            words = self.get(reading if tone is None else reading[:-1] + tone, {})
            for rank, word in enumerate(word for word in words if len(word) == 1):
                ranks[word] = min(rank, ranks.get(word, rank))
        return ranks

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


class TitleIndex:
    """中文維基百科標題的同音索引。直接讀取磁碟對映，只載入查到的頁面。"""
    HEADER = struct.Struct('<8sII')

    def __init__(self, path, singles):
        self.singles = singles
        with path.open('rb') as source:
            self.data = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        magic, self.buckets, size = self.HEADER.unpack_from(self.data)
        self.start = self.HEADER.size + (self.buckets + 1) * 4
        if (magic != b'UTITLE01' or not size or len(self.data) <= self.start
                or struct.unpack_from('<I', self.data, self.start - 4)[0] != len(self.data) - self.start):
            raise ValueError('名稱索引格式或長度不符')

    @lru_cache(maxsize=4096)
    def entries(self, first):
        """傳回前三個音節相符的名稱。桶內依不含聲調的讀音分組，逐字核對實際讀音。"""
        key = ' '.join(reading.rstrip(TONES + ANY) for reading in first).encode()
        bucket = zlib.crc32(key) % self.buckets
        position, end = (self.start + x for x in struct.unpack_from('<II', self.data, self.HEADER.size + bucket * 4))
        found = []
        while position < end:
            stop = position + 1 + self.data[position] * 2
            word = self.data[position + 1:stop].decode('utf-16-le')
            if all(char in self.singles.get(reading, ()) for char, reading in zip(word, first)):
                found.append(word)
            position = stop
        return found

    def spans(self, readings):
        """傳回（起點, 終點, 名稱）。每個音節都必須是該字的合法讀音。"""
        for start in range(len(readings) - 2):
            for word in self.entries(tuple(readings[start:start + 3])):
                end = start + len(word)
                if end <= len(readings) and all(char in self.singles.get(reading, ())
                                                for char, reading in zip(word[3:], readings[start + 3:end])):
                    yield start, end, word

    def variants(self, text, spans, limit):
        """把 text 中的同音字換成名稱。先傳回全部替換的整句，再傳回只換一處的整句。"""
        changes = sorted(((sum(a != b for a, b in zip(word, text[start:end])), start, end, word)
                          for start, end, word in spans if word != text[start:end]),
                         key=lambda x: (x[1] - x[2], x[0], x[1]))
        changes = [change for change in changes if change[0] * 3 <= len(change[3]) * 2]
        merged, taken = list(text), set()
        for _, start, end, word in changes:
            if taken.isdisjoint(range(start, end)):
                merged[start:end] = word
                taken.update(range(start, end))
        found = dict.fromkeys([''.join(merged), *(text[:start] + word + text[end:] for _, start, end, word in changes)])
        found.pop(text, None)
        return list(found)[:limit]

    @staticmethod
    def coverage(text, spans):
        """名稱在 text 中涵蓋的程度。每個名稱計字數減二，彼此不重疊。"""
        best = [0] * (len(text) + 1)
        ends = {}
        for start, end, word in spans:
            if text[start:end] == word:
                ends.setdefault(end, []).append(start)
        for end in range(1, len(best)):
            best[end] = max([best[end - 1], *(best[start] + end - start - 2 for start in ends.get(end, ()))])
        return best[-1]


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
    """結合詞庫、字元統計及注音後驗，搜尋合法的整句候選。"""
    MARGIN = 12.0     # 同一段讀音中，比最好的字詞低這麼多分的不再考慮

    def __init__(self, context, dictionary, weight, width):
        self.log_probability = context.log_probability
        self.lex = dictionary
        self.weight = weight
        self.width = width

    def options(self, readings, start, end, native='', extra=()):
        """傳回同一段讀音的字詞及詞庫分數，單字另含 extra 內的字。"""
        entries = self.lex.get(''.join(readings[start:end]), {})
        length = end - start
        if length == 1 and readings[start][-1] == ANY:
            ranks = self.lex.ranks(readings[start])
            return {word: -0.8 * math.log1p(ranks.get(word, len(ranks))) for word in {**ranks, **dict.fromkeys(extra)}}
        if length == 1:
            words = dict.fromkeys(word for word in entries if len(word) == 1)
            words.update(dict.fromkeys(extra))
            return {word: -0.8 * math.log1p(rank) for rank, word in enumerate(words)}
        return {word: min(2, 0.35 * math.log1p(frequency)) - 0.8 for word, frequency in entries.items()
                if len(word) == length and (word == native[start:end]
                                            or compatible(word, readings[start:end], self.lex.singles))}

    def extend(self, history, text):
        """傳回接上 text 後的字元統計分數與新前文。"""
        score = 0.0
        for char in text:
            gram = history << 16 | ord(char)
            score += self.log_probability(gram)
            history = gram & HISTORY
        return score, history

    def ranked(self, readings, posterior, limit, native=''):
        # 文字相同時只保留分數最高的分詞，避免同一候選佔滿前幾名。
        paths = [dict() for _ in range(len(readings) + 1)]
        paths[0][''] = (0.0, BOUNDARY)
        for start, paths_at_start in enumerate(paths[:-1]):
            if not paths_at_start:
                continue
            prefixes = nsmallest(self.width, paths_at_start.items(), key=lambda item: (-item[1][0], item[0]))
            # 字元統計只看前三字，前三字相同的整句共用一次計算。
            shared = {}
            for text, (prefix_score, history) in prefixes:
                shared.setdefault(history, []).append((text, prefix_score))
            for end in range(start + 1, min(start + 8, len(readings)) + 1):
                reached = paths[end]
                scored = [(prior + self.weight * sum(row.get(char, MISSING)
                                                     for row, char in zip(posterior[start:end], word)), word)
                          for word, prior in self.options(readings, start, end, native, posterior[start]).items()]
                worst = max(scored)[0] - self.MARGIN if scored else 0
                for local, word in scored:
                    if local < worst:
                        continue
                    for before, members in shared.items():
                        gained, history = self.extend(before, word)
                        for text, prefix_score in members:
                            score = gained + (prefix_score + local)
                            composed = text + word
                            existing = reached.get(composed)
                            if existing is None or score > existing[0]:
                                reached[composed] = (score, history)
            paths_at_start.clear()
        final = [(text, value + self.log_probability(history << 16 | BOUNDARY))
                 for text, (value, history) in paths[-1].items()]
        return nsmallest(limit, final, key=lambda item: (-item[1], item[0]))

    def evidence(self, text, readings, posterior):
        """傳回固定文字的字元統計分數，以及最佳分詞的詞庫分數。"""
        score, history = self.extend(BOUNDARY, text)
        best = [0.0] + [-math.inf] * len(text)
        for start in range(len(text)):
            for end in range(start + 1, min(start + 8, len(text)) + 1):
                prior = self.options(readings, start, end, text, posterior[start]).get(text[start:end])
                if prior is not None:
                    best[end] = max(best[end], best[start] + prior)
        return score + self.log_probability(history << 16 | BOUNDARY), best[-1]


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


def fixed_phrases(readings, native, spelling, dictionary):
    """僅在原組字與完整詞條的字形及聲調一致時，保留缺少單字候選的整詞。"""
    if len(native) != len(readings):
        return None
    fixed = {}
    for i, reading in enumerate(readings):
        if i in fixed or len(spelling.get(reading, ())):
            continue
        # 只採用唯一最短詞，拒絕不明確的切分或與其他固定詞重疊。
        for length in range(2, min(8, len(readings)) + 1):
            starts = [j for j in range(max(0, i - length + 1), min(i, len(readings) - length) + 1)
                      if native[j:j+length] in dictionary.get(''.join(readings[j:j+length]), {})]
            if not starts:
                continue
            if len(starts) != 1 or any(j in fixed for j in range(starts[0], starts[0] + length)):
                return None
            start, = starts
            fixed.update(enumerate(native[start:start+length], start))
            break
        else:
            return None
    return fixed or None


def recover_tones(readings, native, dictionary):
    """使用者省略聲調時，原生組字會依整詞補上。傳回補好聲調的讀音，沒有補調時傳回原讀音。"""
    singles = dictionary.singles
    options = {i: [reading + tone for tone in TONES if char in singles.get(reading + tone, ())]
               for i, (reading, char) in enumerate(zip(readings, native))
               if reading[-1] not in TONES and char not in singles.get(reading, ())}
    result = list(readings)
    for i, tones in options.items():
        if not tones or result[i] != readings[i]:
            continue
        # 詞典中的異讀不是補調。其餘以涵蓋此字的最長整詞決定聲調。
        spans = sorted(((start, end) for start in range(max(0, i - 7), i + 1)
                        for end in range(max(i, start + 1) + 1, min(start + 8, len(readings)) + 1)),
                       key=lambda span: span[0] - span[1])
        if any(native[a:b] in dictionary.get(''.join(readings[a:b]), {}) for a, b in spans):
            continue
        for start, end in spans:
            choices = [options.get(j) or [readings[j]] for j in range(start, end)]
            found = next((path for path in product(*choices)
                          if native[start:end] in dictionary.get(''.join(path), {})), None)
            if found:
                result[start:end] = found
                break
        else:
            result[i] = tones[0]
    return result
