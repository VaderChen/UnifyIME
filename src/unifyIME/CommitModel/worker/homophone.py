"""以現有注音、遮罩分數和搭配頻率重排同調候選，不保存字詞身分。"""
import math
from zipfile import BadZipFile

import numpy as np


MIN_CONFIDENCE = 0.8
WORD_LENGTH = 22
FEATURES = 54


def candidate_features(text, phones, prefix, i, post, scores, mass, words, simplified):
    """只依共同的原始子句計分。每列的最後 20 欄為相對於同組最大值的差。"""
    original = text[i]
    phonetic = sorted(post, key=lambda c: post[c][0], reverse=True)
    masked = sorted(scores, key=lambda c: (-scores[c], c))
    if len(phonetic) < 2 or len(masked) < 2 or original not in scores:
        return (), None
    order = [phonetic[0], masked[0], original, *phonetic[1:4], *masked[1:3]]
    chars = [c for c in dict.fromkeys(order) if c in scores]
    if len(chars) < 2:
        return (), None

    def level(value):
        return max(-14., value)

    n = len(text)
    peak = scores[masked[0]]
    context = [n / 20, i / n, i == 0, i + 1 == n, level(mass), level(peak - mass),
               level(scores[masked[1]] - mass), post[phonetic[0]][0], level(post[phonetic[1]][0]),
               phonetic[0] == masked[0], phonetic[0] in words.variant.get(masked[0], ())]
    top = list(map(max, zip(*post.values())))
    neighbors = text[:i] + text[i+1:]
    records = []
    for c in chars:
        probs = post.get(c, (-50.,) * 3)
        values = [level(x) for x in probs]
        values.extend(math.exp(x) for x in probs)
        values.extend(x >= y for x, y in zip(probs, top))
        score = scores[c]
        values.extend((level(score), level(score - mass), math.exp(score - mass),
                       level(score - peak), score == peak))
        values.extend((c in simplified, c in prefix[-24:], c in neighbors))
        values.extend(words.usage(text, phones, i, c))
        records.append(values)
    maxima = list(map(max, zip(*records)))
    return chars, np.asarray([v + context + [v[j] - maxima[j] for j in (*range(14), *range(17, 23))]
                              for v in records], dtype=np.float32)


class HomophoneRanker:
    def __init__(self, path, words, mask):
        self.count = words.count
        self.lexicon = words.lexicon
        self.variant = mask.variant
        self.simplified = mask.simplified
        self.allowed = mask.allowed
        shapes = {'mean': (FEATURES,), 'scale': (FEATURES,), '0_weight': (16, FEATURES),
                  '0_bias': (16,), '2_weight': (1, 16)}
        try:
            with np.load(path, allow_pickle=False) as data:
                params = {name: data[name] for name in shapes}
        except (BadZipFile, EOFError, KeyError, TypeError) as error:
            raise ValueError('同音排序檔案不完整') from error
        if any(p.shape != shapes[k] or p.dtype != np.float32 or not np.isfinite(p).all()
               for k, p in params.items()) or np.any(params['scale'] <= 0):
            raise ValueError('同音排序參數不符')
        self.mean = params['mean']
        self.scale = params['scale']
        self.weight = params['0_weight'].T
        self.bias = params['0_bias']
        self.output = params['2_weight'][0]

    def usage(self, text, phones, i, char):
        n = len(text)
        proposal = text[:i] + char + text[i+1:]
        previous = math.log1p(self.count(proposal[i-1:i+1])) if i else -1
        following = math.log1p(self.count(proposal[i:i+2])) if i+1 < n else -1
        seen = [0] * 5
        known = 0
        for start in range(max(0, i-3), i+1):
            for end in range(max(start+2, i+1), min(n, start+4)+1):
                span = end - start
                word = proposal[start:end]
                if span >= 3:
                    seen[span] = max(seen[span], self.count(word))
                if span > known and word in self.lexicon.get(''.join(phones[start:end]), {}):
                    known = span
        return [math.log1p(self.count(char)), previous, following,
                math.log1p(seen[3]), math.log1p(seen[4]), known]

    def winner(self, features):
        normalized = (features - self.mean) / self.scale
        hidden = np.maximum(normalized @ self.weight + self.bias, 0)
        logits = hidden @ self.output
        index = int(np.argmax(logits))
        confidence = 1. / np.exp(logits - logits[index]).sum()
        return index if confidence >= MIN_CONFIDENCE else None

    def choose(self, text, phones, prefix, i, posterior, sources, values):
        old = text[i]
        legal = self.allowed[phones[i]]
        ids = np.asarray(sorted(legal), dtype=np.int32)
        logits = values[ids]
        # 兩個首選都和原字相同時，省去全詞表正規化與詞頻查詢。
        if legal[ids[logits.argmax()]] == old and max(posterior, key=posterior.get) == old:
            return old
        shortlisted = sorted(posterior, key=posterior.get, reverse=True)[:8]
        models = [source[i] if source else {} for source in sources]
        selected = set(shortlisted + [old]) | {max(row, key=row.get) for row in models if row}
        post = {c: tuple(row.get(c, -50.) for row in (posterior, *models)) for c in sorted(selected)}
        peak = float(values.max())
        norm = peak + math.log(float(np.exp(values - peak).sum()))
        high = float(logits.max())
        mass = high + math.log(float(np.exp(logits - high).sum())) - norm
        scores = {legal[j]: float(values[j]) - norm for j in ids}
        chars, matrix = candidate_features(text, phones, prefix, i, post, scores, mass, self, self.simplified)
        if matrix is None:
            return old
        index = self.winner(matrix)
        if index is None:
            return old
        char = chars[index]
        if char == old or char in self.simplified or char in self.variant.get(old, ()):
            return old
        return char if scores[char] - scores[old] > 1 or matrix[index, WORD_LENGTH] >= 2 else old

    def select(self, text, phones, prefix, posterior, sources, evidence):
        result = list(text)
        for i, values in evidence.items():
            if values is None:
                continue
            result[i] = self.choose(text, phones, prefix, i, posterior[i], sources, values)
        # 即使原生組字與 AI 不同，仍保護原文中每個完整詞。
        for i, (old, new) in enumerate(zip(text, result)):
            if old == new:
                continue
            for start in range(max(0, i-7), i+1):
                for end in range(max(start+2, i+1), min(len(text), start+8)+1):
                    entries = self.lexicon.get(''.join(phones[start:end]), {})
                    if text[start:end] in entries and ''.join(result[start:end]) not in entries:
                        return text
        return ''.join(result)
