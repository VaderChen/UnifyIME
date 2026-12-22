"""同調候選的軟體語境排序。僅在先前的語境檢查都保留原句時啟用。"""

from bisect import bisect_left
from io import BytesIO
import math
import struct
import sys
from zipfile import BadZipFile, ZipFile, ZIP_STORED

import numpy as np


def binary_file(path, maximum):
    if not 16 <= path.stat().st_size <= maximum or sys.byteorder != 'little':
        raise ValueError('軟體語境資料長度或平台位元組順序不符')
    return path.read_bytes()


def sorted_keys(keys):
    values = np.asarray(keys)
    return len(values) > 0 and np.all(values[1:] > values[:-1])


class Topic:
    """只收集未修改位置的一、二字特徵，遮住的位置與非漢字都會中斷相鄰關係。"""

    def __init__(self, path):
        data = binary_file(path, 500 * 1024)
        magic, count, self.offset = struct.unpack_from('<8sIf', data)
        if magic != b'USECTOR1' or not math.isfinite(self.offset) or len(data) != 16 + 8 * count:
            raise ValueError('軟體語境分類器的標頭或長度無效')
        self.keys = memoryview(data)[16:16 + count * 4].cast('I')
        self.values = memoryview(data)[16 + count * 4:].cast('f')
        if not sorted_keys(self.keys) or not np.isfinite(np.asarray(self.values)).all():
            raise ValueError('軟體語境分類器的索引或權重無效')

    def score(self, line, skip):
        prev = length = 0
        total = 0.
        found = False
        for i, char in enumerate(line):
            v = ord(char)
            if i == skip or not 0x3400 <= v <= 0x9fff:
                prev = 0
                continue
            length += 1
            for token in (v, (prev << 16) | v) if prev else (v,):
                k = bisect_left(self.keys, token)
                if k < len(self.keys) and self.keys[k] == token:
                    total += self.values[k]
                    found = True
            prev = v
        if not found:
            return .5
        z = self.offset + total / math.sqrt(length)
        return 1. / (1. + math.exp(-min(50., max(-50., z))))


class Usage:
    def __init__(self, path):
        data = binary_file(path, 6 * 1024 * 1024)
        if data[:8] != b'UTECH001' or (len(data) - 8) % 10:
            raise ValueError('技術用語索引標頭無效')
        boundary = 8 + ((len(data) - 8) // 10) * 8
        self.keys = memoryview(data)[8:boundary].cast('Q')
        self.values = memoryview(data)[boundary:].cast('H')
        if not sorted_keys(self.keys) or not np.all(np.asarray(self.values) >= 8):
            raise ValueError('技術用語索引或次數無效')

    def get(self, word):
        key = int.from_bytes(word.encode('utf-16-be'), 'big')
        p = bisect_left(self.keys, key)
        if p == len(self.keys) or self.keys[p] != key:
            return 0, 0
        value = self.values[p]
        return value >> 2, (value & 3) + 1


class TechnicalContext:
    # 26 欄描述候選與輸入，其餘依次為原文、提案及兩者相減的 24 欄語料特徵。
    SHAPES = {'mean': (98,), 'scale': (98,), 'weight': (98, 64), 'bias': (64,),
              'out': (64,), 'constant': (1,)}

    @classmethod
    def load_weights(cls, path):
        # 本版以 np.savez 儲存固定規格的陣列，外層模型包才壓縮。
        # 先核對成員長度與形狀，再從原始位元組讀取浮點數，避免依損壞的檔頭配置記憶體。
        data = binary_file(path, 128 * 1024)
        result = {}
        try:
            with ZipFile(BytesIO(data)) as archive:
                names = sorted(key + '.npy' for key in cls.SHAPES)
                if sorted(archive.namelist()) != names:
                    raise ValueError('軟體語境排序檔的參數清單不符')
                for key, shape in cls.SHAPES.items():
                    info = archive.getinfo(key + '.npy')
                    size = math.prod(shape) * 4
                    if (info.compress_type != ZIP_STORED or info.compress_size != info.file_size
                            or not size < info.file_size <= size + 1024):
                        raise ValueError('軟體語境排序檔的參數長度不符')
                    stream = BytesIO(archive.read(info))
                    if np.lib.format.read_magic(stream) != (1, 0):
                        raise ValueError('軟體語境排序檔的陣列格式不符')
                    dims, column_major, dtype = np.lib.format.read_array_header_1_0(stream)
                    if dims != shape or dtype != np.float32 or stream.tell() + size != info.file_size:
                        raise ValueError('軟體語境排序檔的參數規格不符')
                    array = np.frombuffer(stream.read(), dtype=np.float32)
                    if not np.isfinite(array).all() or (key == 'scale' and np.any(array <= 0)):
                        raise ValueError('軟體語境排序參數無效')
                    result[key] = array.reshape(shape, order='F' if column_major else 'C')
        except (BadZipFile, EOFError, KeyError, TypeError, RuntimeError, struct.error, SyntaxError,
                OverflowError, RecursionError) as error:
            raise ValueError('軟體語境排序檔不完整') from error
        return result

    def __init__(self, folder, words, mask):
        self.params = self.load_weights(folder / 'rank.npz')
        self.topic = Topic(folder / 'sector.bin')
        self.terms = Usage(folder / 'usage.dat')
        self.words = words
        self.mask = mask

    def usage(self, text, i):
        """統計包含第 i 字的搭配。區分左右、字數、一般頻次及技術來源數。"""
        result = [0.] * 24
        n, sources = self.terms.get(text[i])
        result[:3] = [math.log1p(n), math.log1p(self.words.count(text[i])), sources]
        for a in range(max(0, i-3), i+1):
            for b in range(max(i+1, a+2), min(len(text), a+4)+1):
                word = text[a:b]
                count, sources = self.terms.get(word)
                freq = math.log1p(count)
                general = math.log1p(self.words.count(word))
                width = b - a
                side = 0 if a == i else 1 if b == i+1 else 2
                for j, value in ((1 + width, freq), (4 + width, general), (7 + width, sources),
                                 (12 + side, freq), (15 + side, general), (18 + side, sources)):
                    result[j] = max(result[j], value)
                if count:
                    result[21] += 1
                    result[22] = max(result[22], freq - .55 * general)
                    result[23] = max(result[23], width)
        return result

    def words_at(self, text, phones, i):
        bounds = {}
        for start in range(max(0, i-7), i+1):
            for end in range(max(i+1, start+2), min(len(text), start+8)+1):
                entries = self.words.lexicon.get(''.join(phones[start:end]))
                if entries:
                    bounds[start, end] = entries
        return bounds

    @staticmethod
    def spans(text, bounds):
        return {(a, b) for (a, b), choices in bounds.items() if text[a:b] in choices}

    def candidates(self, text, phones, left, native, posterior, protected, evidence, sources=()):
        prefix = left[-24:]
        line = prefix + text
        length = len(text)
        for i, values in evidence.items():
            if values is None or i in protected or not 0 <= i < length:
                continue
            old = text[i]
            phone = phones[i]
            score = posterior[i]
            if old not in score or score[old] >= math.log(.99) or not all(map(math.isfinite, score.values())):
                continue
            slot = len(prefix) + i
            confidence = self.topic.score(line, slot)
            if not math.isfinite(confidence) or confidence < .8:
                continue
            allowed = self.mask.allowed.get(phone, {})
            mask = {char: float(values[k]) for k, char in allowed.items()}
            if old not in mask or not all(map(math.isfinite, mask.values())):
                continue
            # 與擷取訓練特徵時一致。只保留前八、來源首選、原生及目前字的注音分數。
            retained = set(sorted(score, key=score.get, reverse=True)[:8])
            retained.update((old, native[i]))
            for source in sources:
                if source and source[i]:
                    retained.add(max(source[i], key=source[i].get))
            choices = set(sorted((c for c in retained if c in score), key=lambda c: (-score[c], c))[:8])
            choices.update(sorted(mask, key=lambda c: (-mask[c], c))[:3])
            choices.add(native[i])
            choices.difference_update(self.mask.simplified)
            choices.difference_update(self.mask.variant.get(old, ()))
            choices.discard(old)
            choices.intersection_update(mask)
            choices.intersection_update(self.words.lexicon.singles.get(phone, ()))
            if not choices:
                continue
            peak = max(mask.values())
            best = max(score.values())
            bounds = self.words_at(text, phones, i)
            original = self.spans(text, bounds)
            before = None
            neighbors = text[:i] + text[i+1:]
            for char in sorted(choices):
                proposal = text[:i] + char + text[i+1:]
                updated = self.spans(proposal, bounds)
                # 保護每一個已成立的詞，包括重疊詞。仍須是同一組含調音節。
                if not original <= updated:
                    continue
                revised = prefix + proposal
                if not any(self.terms.get(revised[a:a+2])[0]
                           for a in (slot-1, slot) if 0 <= a < len(line)-1):
                    continue
                if before is None:
                    before = self.usage(line, slot)
                after = self.usage(revised, slot)
                sound = score.get(char, -16.) if char in retained else -16.
                features = [
                    confidence, min(20, length) / 20., i / length, i == 0, i == length-1,
                    old == native[i], char == native[i],
                    max((b-a for a, b in original), default=0), max((b-a for a, b in updated), default=0),
                    not original <= updated, len(original), len(updated), old in prefix, char in prefix,
                    old in neighbors, char in neighbors,
                    max(-14., sound), max(-14., score[old]), sound == best, score[old] == best,
                    max(-16., mask[char]-peak), max(-16., mask[old]-peak), mask[char] == peak, mask[old] == peak,
                    min(14., max(-14., sound-score[old])), min(16., max(-16., mask[char]-mask[old])),
                ]
                yield proposal, features + before + after + [b-a for a, b in zip(before, after)]

    def select(self, text, phones, left, native, posterior, protected, evidence, sources=()):
        if not 3 <= len(text) == len(native) == len(phones) == len(posterior):
            return text
        proposals = list(self.candidates(text, phones, left, native, posterior, protected, evidence, sources))
        if not proposals:
            return text
        words, features = zip(*proposals)
        x = np.asarray(features, dtype=np.float32)
        p = self.params
        with np.errstate(invalid='raise', over='raise', divide='raise'):
            hidden = np.maximum((x - p['mean']) / p['scale'] @ p['weight'] + p['bias'], 0.)
            logits = hidden @ p['out'] + p['constant'][0]
        if not np.isfinite(logits).all():
            return text
        winners = sorted(((v, i) for i, v in enumerate(logits) if v >= 1.), reverse=True)
        if not winners or (len(winners) > 1 and winners[0][0] - winners[1][0] < 1.):
            return text
        return words[winners[0][1]]
