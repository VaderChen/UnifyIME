"""在獨立標題索引尋找同音專名。索引只用於提交排序，不改動個人詞庫或一般候選。"""
from functools import lru_cache
import math
import mmap
import struct
import zlib

HEADER = struct.Struct('<8sII')
RANGE = struct.Struct('<II')
BUCKETS = 1 << 19
START = HEADER.size + (BUCKETS + 1) * 4
MAX_LENGTH = 12


class TitleContext:
    def __init__(self, path, words, mask):
        self.lexicon = words.lexicon
        self.count = words.count
        self.total = words.context.total
        self.aliases = words.aliases
        self.variants = mask.variant
        self.simplified = mask.simplified
        with path.open('rb') as stream:
            data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        if len(data) < START:
            data.close()
            raise ValueError('名稱索引過短')
        magic, buckets, size = HEADER.unpack_from(data)
        payload = len(data) - START
        if (magic != b'UTITLE01' or buckets != BUCKETS or not size
                or not 7 * size <= payload <= (1 + 2 * MAX_LENGTH) * size
                or struct.unpack_from('<I', data, HEADER.size)[0] != 0
                or struct.unpack_from('<I', data, START - 4)[0] != payload):
            data.close()
            raise ValueError('名稱索引格式或長度不符')
        self.data = data
        self.entries = lru_cache(maxsize=1024)(self._entries)

    def close(self):
        self.entries.cache_clear()
        self.data.close()

    def _entries(self, first):
        # 桶號只用於縮小範圍。查表後仍依實際輸入逐音節核對，包括聲調。
        key = ' '.join(p.rstrip('ˇˋˊ˙') for p in first).encode()
        bucket = zlib.crc32(key) & (BUCKETS - 1)
        lo, hi = RANGE.unpack_from(self.data, HEADER.size + bucket * 4)
        if not lo <= hi <= len(self.data) - START:
            raise ValueError('名稱索引偏移錯誤')
        prefix = [self.lexicon.singles.get(p, ()) for p in first]
        pos = START + lo
        end = START + hi
        result = []
        while pos < end:
            length = self.data[pos]
            stop = pos + 1 + length * 2
            if not 3 <= length <= MAX_LENGTH or stop > end:
                raise ValueError('名稱長度或索引邊界錯誤')
            word = self.data[pos+1:stop].decode('utf-16-le')
            if len(word) == length and all(word[i] in options for i, options in enumerate(prefix)):
                result.append(word)
            pos = stop
        return tuple(result)

    def _alternatives(self, text, phones):
        n = len(text)
        existing = []
        candidates = {}
        singles = self.lexicon.singles
        for i in range(n - 2):
            for word in self.entries(tuple(phones[i:i+3])):
                j = i + len(word)
                if j > n or any(word[k-i] not in singles.get(phones[k], ()) for k in range(i+3, j)):
                    continue
                original = text[i:j]
                if original == word:
                    existing.append((i, j))
                    continue
                distance = sum(x != y for x, y in zip(original, word))
                if distance * 3 > len(word) * 2:
                    continue
                # 同距離有多個可能名稱時保留原文。
                key = (i, j)
                best, previous = candidates.get(key, (MAX_LENGTH + 1, None))
                if distance < best:
                    candidates[key] = (distance, word)
                elif distance == best and word != previous:
                    candidates[key] = (best, None)
        for (i, j), (distance, word) in candidates.items():
            if not word:
                continue
            changes = [k for k in range(i, j) if text[k] != word[k-i]]
            if any(b-a >= j-i and any(a <= k < b for k in changes) for a, b in existing):
                continue
            yield i-j, distance, i, word, changes

    def _compatible(self, text, phones, posterior, protected, i, word, changes):
        n = len(word)
        j = i + n
        old = text[i:j]
        if self.aliases.get(old, old) == self.aliases.get(word, word):
            return False
        for k in changes:
            before, after = text[k], word[k-i]
            if (k in protected or after in self.simplified or after in self.variants.get(before, ())
                    or before not in self.lexicon.singles.get(phones[k], ())
                    or posterior[k].get(before, -math.inf) >= math.log(.99)
                    or self.count(before) * 1000 >= self.total * n):
                return False
            # 常見三字組合、跨界詞或相同長度的完整詞均不拆換。
            for p in range(max(0, k-2), min(k+1, len(text)-2)):
                if self.count(text[p:p+3]) >= 4:
                    return False
            for start in range(max(0, k-7), k+1):
                for end in range(max(start+2, k+1), min(len(text), start+8)+1):
                    if i <= start and end <= j and end-start < n:
                        continue
                    if text[start:end] in self.lexicon.get(''.join(phones[start:end]), {}):
                        return False
        return True

    def select(self, text, phones, posterior, protected):
        if not 3 <= len(text) == len(phones) == len(posterior):
            return text
        result = list(text)
        occupied = set()
        for _, _, i, word, changes in sorted(self._alternatives(text, phones)):
            span = range(i, i+len(word))
            if not occupied.isdisjoint(span):
                continue
            if self._compatible(text, phones, posterior, protected, i, word, changes):
                result[i:i+len(word)] = word
                occupied.update(span)
        return ''.join(result)
