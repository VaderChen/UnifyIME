"""同音整詞重排。整詞、相鄰字與整句分開評分，每次最多採納一個詞。"""
import math
import mlx.core as mx
import numpy as np


class PhraseContext:
    def __init__(self, dictionary, masked, boundary):
        self.dictionary = dictionary
        self.masked = masked
        self.boundary = boundary

    def candidates(self, text, phones, posterior, protected):
        # 所有變更均需有同一音節、同一聲調的單字證據。不可只比較串起來的注音。
        lex = self.dictionary
        vocab = self.masked.vocab
        original = []
        possible = {}
        for start in range(len(text) - 1):
            for end in range(start + 2, min(start + 8, len(text)) + 1):
                words = lex.get(''.join(phones[start:end]))
                if not words:
                    continue
                old = text[start:end]
                if old in words:
                    original.append((start, end, words))
                for word in words:
                    if len(word) != len(old) or word == old:
                        continue
                    if any(c not in lex.singles.get(phones[i], ()) or c in self.masked.simplified
                           for i, c in enumerate(word, start)):
                        continue
                    changes = tuple((i, c) for i, c in enumerate(word, start) if c != text[i])
                    if any(i in protected or c in self.masked.variant.get(text[i], ())
                           or c not in vocab or text[i] not in vocab or c not in posterior[i]
                           or text[i] not in posterior[i]
                           for i, c in changes):
                        continue
                    possible.setdefault(changes, []).append((start, end))

        viable = []
        for changes, spans in possible.items():
            if not all(math.isfinite(posterior[i][c]) and math.isfinite(posterior[i][text[i]])
                       for i, c in changes):
                continue
            gap = sum(max(-9., posterior[i][c]) - max(-9., posterior[i][text[i]])
                      for i, c in changes)
            if gap < -3:
                continue
            proposal = list(text)
            for i, c in changes:
                proposal[i] = c
            proposal = ''.join(proposal)
            # 每個已成立的整詞都須繼續存在，包含相鄰位置的重疊詞。
            if any(proposal[x:y] not in words for x, y, words in original):
                continue
            start, end = max(spans, key=lambda span: span[1] - span[0])
            viable.append((gap, proposal, tuple(i for i, _ in changes), start, end))
        # 限制單次推論工作量。超過上限時不讓同分詞因字典順序取得優先權。
        viable.sort(reverse=True)
        if len(viable) > 3:
            viable = [item for item in viable if item[0] > viable[3][0]]
        return viable

    def scores(self, text, left, options):
        vocab = self.masked.vocab
        prefix = [101] + [vocab.get(c, 100) for c in left[-24:]]
        offset = len(prefix)
        requests = {}
        refs = []
        for _, other, diff, start, end in options:
            items = []
            for sign, word in ((-1, text), (1, other)):
                tokens = prefix + [vocab.get(c, 100) for c in word] + [102]
                for i in range(max(0, start - 1), min(len(text), end + 1)):
                    if word[i] not in vocab:
                        continue
                    pos = offset + i
                    seq = tokens.copy()
                    seq[pos] = 103
                    index = requests.setdefault((tuple(seq), pos), len(requests))
                    items.append((0 if i in diff else 1, index, tokens[pos], sign))
            refs.append(items)
        # 每一批的句長相同，完全相同的遮罩輸入只推論一次。
        pending = list(requests)
        values = np.zeros((len(options), 2), dtype=np.float64)
        for base in range(0, len(pending), 16):
            batch = pending[base:base + 16]
            sequences, positions = zip(*batch)
            logits = self.masked.logits(mx.array(sequences, dtype=mx.int32), mx.array(positions, dtype=mx.int32))
            total = mx.logsumexp(logits, axis=1, keepdims=True)
            selected = [(k, col, row - base, token, sign) for k, items in enumerate(refs)
                        for col, row, token, sign in items if base <= row < base + len(batch)]
            _, _, indices, labels, _ = zip(*selected)
            # 保留全詞表的正規化常數，只對實際會讀取的位置相減。
            rows = mx.array(indices)
            scores = np.asarray(logits[rows, mx.array(labels)] - total[rows, 0])
            for (k, col, _, _, sign), score in zip(selected, scores):
                values[k, col] += sign * float(score)
        return values

    def can_improve(self, text, option, evidence):
        # 只改一個字時，遮掉該字的兩份輸入完全相同。直接比較上一階段已算好的分數。
        _, word, diff, _, _ = option
        if len(diff) != 1 or evidence is None:
            return True
        i, = diff
        row = evidence.get(i)
        if row is None:
            return True
        before = float(row[self.masked.vocab[text[i]]])
        after = float(row[self.masked.vocab[word[i]]])
        return math.isfinite(before) and math.isfinite(after) and after > before

    def select(self, text, phones, left, posterior, protected, evidence=None):
        if len(text) < 2 or len(text) != len(phones) or len(posterior) != len(text):
            return text
        options = [item for item in self.candidates(text, phones, posterior, protected)
                   if self.can_improve(text, item, evidence)]
        if not options:
            return text
        # 變更字的分數須提高，未改動的鄰字也要比原句更容易預測。
        accepted = []
        for option, (direct, edge) in zip(options, self.scores(text, left, options)):
            if math.isfinite(direct) and math.isfinite(edge) and direct > 0 and edge > 2:
                accepted.append((option, direct, edge))
        if not accepted:
            return text
        words = [text] + [entry[0][1] for entry in accepted]
        raw, endings = self.boundary.with_boundary(left[-36:], words)
        total = raw + .25 * endings
        ranked = []
        for i, ((gap, other, diff, _, _), direct, edge) in enumerate(accepted, 1):
            improvement = float(total[i] - total[0])
            if improvement > 0 and math.isfinite(improvement):
                score = (direct + .45 * edge) / len(diff) + .6 * improvement + .35 * gap
                ranked.append((score, other))
        ranked.sort(reverse=True)
        if not ranked or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 1):
            return text
        return ranked[0][1]
