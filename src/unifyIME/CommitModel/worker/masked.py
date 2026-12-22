"""用左右文比對單字。只考慮原詞典內完全相同讀音的繁體候選。"""
from collections import defaultdict

import mlx.core as mx
from mlx.nn import gelu
import numpy as np

from lattice import compatible


class MaskedContext:
    def __init__(self, model, tokenizer, singles, unihan):
        self.w, meta = mx.load(model, return_metadata=True)
        self.opts = dict(bits=int(meta['bits']), group_size=int(meta['group']))
        mx.eval(*self.w.values())
        vocab = tokenizer.get_vocab()
        if (len(vocab) != 21128 or [vocab.get(s) for s in ('[UNK]', '[CLS]', '[SEP]', '[MASK]')]
                != [100, 101, 102, 103]):
            raise ValueError('遮罩模型與共用中文詞表不符')
        self.vocab = vocab
        self.allowed = {p: {vocab[c]: c for c in cs if c in vocab} for p, cs in singles.items()}
        self._load_variants(singles, unihan)

    def _load_variants(self, singles, unihan):
        self.variant = defaultdict(set)
        traditional = defaultdict(set)
        kinds = {'kTraditionalVariant', 'kSimplifiedVariant', 'kZVariant',
                 'kSemanticVariant', 'kSpecializedSemanticVariant'}
        direct, equivalent = set(), set()
        with unihan.open() as stream:
            for line in stream:
                fields = line.rstrip().split('\t')
                if len(fields) != 3 or fields[1] not in kinds:
                    continue
                char = chr(int(fields[0][2:], 16))
                for item in fields[2].split():
                    other = chr(int(item.split('<')[0][2:], 16))
                    if fields[1] in ('kTraditionalVariant', 'kSimplifiedVariant'):
                        direct.update(((char, other), (other, char)))
                    elif fields[1] == 'kZVariant':
                        equivalent.update(((char, other), (other, char)))
                    self.variant[char].add(other)
                    self.variant[other].add(char)
                    if fields[1] == 'kTraditionalVariant':
                        traditional[char].add(other)
        self.simplified = {k for k, v in traditional.items() if k not in v}
        # 分開記錄字形及語義關聯。只保留至少有一個共同帶調讀音的配對。
        self.form_peers = set()
        self.meaning_peers = set()
        for letters in singles.values():
            if len(letters) < 2:
                continue
            for ch in letters:
                if ch in self.simplified:
                    continue
                for other in self.variant.get(ch, ()):
                    if other == ch or other in self.simplified or other not in letters:
                        continue
                    pair = (ch, other)
                    if pair in equivalent:
                        continue
                    if pair in direct:
                        self.form_peers.add(pair)
                    else:
                        self.meaning_peers.add(pair)

    def warm(self):
        # 先以合成遮罩初始化運算核心，避免佔用第一次送字的等待時間。
        mx.eval(self.logits(mx.array([[101, 103, 102]]), mx.array([1])))

    def linear(self, name, x):
        w = self.w
        return mx.quantized_matmul(x, w[name+'.w'], w[name+'.s'], w[name+'.z'], **self.opts) + w[name+'.b']

    def norm(self, name, x):
        return mx.fast.layer_norm(x, self.w[name+'.g'], self.w[name+'.b'], 1e-12)

    def logits(self, ids, positions):
        # 同一子句的遮罩位置共用一批，長度相同，無須補零。
        batch, width = ids.shape
        rows = mx.arange(batch)
        embeds = mx.dequantize(*(self.w['words.'+k][ids] for k in ('w', 's', 'z')), **self.opts)
        x = self.norm('embed', embeds + self.w['positions'][:width])
        for layer in range(12):
            name = f'{layer}.'
            qkv = self.linear(name+'qkv', x).reshape(batch, width, 3, 12, 64)
            q, k, v = [y.squeeze(2).transpose(0, 2, 1, 3) for y in mx.split(qkv, 3, axis=2)]
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            attn = attn.transpose(0, 2, 1, 3).reshape(batch, width, 768)
            # 末層注意力後只保留遮罩字，後續各位置互不影響。
            if layer == 11:
                x, attn = x[rows, positions], attn[rows, positions]
            x = self.norm(name+'attn_norm', x + self.linear(name+'attn', attn))
            x = self.norm(name+'out_norm', x + self.linear(name+'out', gelu(self.linear(name+'ff', x))))
        h = self.norm('mlm_norm', gelu(self.linear('mlm', x)))
        return self.linear('words', h).astype(mx.float32)

    @staticmethod
    def review_positions(text, native, count):
        """有分歧或未見的搭配時，只重算該區及相鄰兩字，完整前後文保持不變。"""
        if len(text) != len(native):
            return set()
        centers = {i for i, (a, b) in enumerate(zip(text, native)) if a != b}
        for i in range(1, len(text)):
            if not count(text[i - 1:i + 1]):
                centers.update((i - 1, i))
        return {j for i in centers for j in range(max(0, i - 2), min(len(text), i + 3))}

    @staticmethod
    def respects_phrases(original, native, candidate, phones, dictionary):
        """原生及排序都選中的完整詞，改寫後仍須有同詞界、同讀音的詞條。"""
        if not len(original) == len(native) == len(candidate) == len(phones):
            return False
        for i, (old, new) in enumerate(zip(original, candidate)):
            if old == new or native[i] != old:
                continue
            for start in range(max(i - 7, 0), i + 1):
                for end in range(max(start + 2, i + 1), min(len(phones), start + 8) + 1):
                    word = original[start:end]
                    if word != native[start:end]:
                        continue
                    span = phones[start:end]
                    entries = dictionary.get(''.join(span), {})
                    other = candidate[start:end]
                    if word in entries and (other not in entries or not compatible(other, span, dictionary.singles)):
                        return False
        return True

    def select(self, prefix, phones, text, protected, *, native=None, dictionary=None, evidence=None):
        if len(text) != len(phones):
            return text
        indices = [i for i, p in enumerate(phones)
                   if (i not in protected or (evidence and i in evidence)) and len(self.allowed.get(p, ())) >= 2
                   and self.vocab.get(text[i]) in self.allowed[p]]
        if not indices:
            return text
        left = prefix[-24:]
        tokens = np.array([101] + [self.vocab.get(c, 100) for c in left + text] + [102], dtype=np.int32)
        output = list(text)
        extra = {}
        corroborated = native is not None and len(native) == len(text) and dictionary is not None
        # 分批限制峰值，所有候選沿用相同原文，避免前面的改動帶動後面。
        for offset in range(0, len(indices), 16):
            batch = indices[offset:offset + 16]
            positions = np.array(batch, dtype=np.int32) + (1 + len(left))
            ids = np.tile(tokens, (len(batch), 1))
            ids[np.arange(len(batch)), positions] = 103
            scores = self.logits(mx.array(ids), mx.array(positions))
            current = tokens[positions]
            diff = mx.max(scores, axis=1) - scores[mx.arange(len(batch)), mx.array(current)]
            keep = np.flatnonzero(np.array(diff) > (2 if corroborated else 4))
            # 兩個排序步驟共用同一批遮罩推論，額外檢查的位置不參與原本的直接替換。
            if evidence:
                review = set(keep.tolist())
                keep = np.asarray([k for k, i in enumerate(batch) if k in review or i in evidence])
            if not len(keep):
                continue
            # 兩條篩選路徑都依原列序保留，每列至多一次。全保留時直接取回原矩陣。
            if len(keep) != len(batch):
                scores = scores[mx.array(keep.astype(np.int32))]
            for k, values in zip(keep, np.array(scores)):
                i = batch[k]
                if evidence and i in evidence:
                    evidence[i] = values
                    if i in protected or k not in review:
                        continue
                output[i] = self.choose(values, current[k], phones[i], text[i])
                if dictionary is not None and output[i] == text[i]:
                    candidate = self.homophone(values, current[k], phones[i], text[i],
                                               native[i] if corroborated else None)
                    if candidate != text[i]:
                        extra[i] = candidate
        if extra and native is not None:
            # 額外改字若破壞既有整詞，仍可保留原來的前八名提案。
            extended = ''.join(extra.get(i, c) for i, c in enumerate(output))
            if self.respects_phrases(text, native, extended, phones, dictionary):
                return extended
        return ''.join(output)

    def homophone(self, scores, current, phone, char, native=None):
        """同調首選須同時有整張詞表與同音字內的機率支持。"""
        allowed = self.allowed[phone]
        ids = np.asarray(sorted(allowed), dtype=np.int32)
        subset = scores[ids]
        index = int(np.argmax(subset))
        best = subset[index]
        candidate = allowed[ids[index]]
        if best - scores[current] <= (2 if candidate == native else 4):
            return char
        if candidate in self.variant.get(char, ()) or candidate in self.simplified:
            return char
        confidence = 1 / np.exp(subset - best).sum()
        if not confidence >= 0.80:
            return char
        # 同一位置的原生詞庫組字也選這個字時，仍需通過上層整詞保護。
        if candidate == native:
            return candidate
        peak = scores.max()
        probability = np.exp(best - peak) / np.exp(scores - peak).sum()
        return candidate if probability >= 0.001 else char

    def choose(self, scores, current, phone, char):
        # 先看整個詞表的前八名，避免在少數同音字間強迫選出低機率替代字。
        top = np.argpartition(-scores, 7)[:8]
        for token in top[np.argsort(-scores[top], kind='stable')]:
            if scores[token] - scores[current] <= 4:
                break
            candidate = self.allowed[phone].get(token)
            if candidate is None:
                continue
            if candidate in self.variant.get(char, ()) or candidate in self.simplified:
                break
            return candidate
        return char
