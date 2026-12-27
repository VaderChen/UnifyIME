"""依整句讀音和前後文字，計算每個音節合法漢字的機率。"""
import math

import mlx.core as mx
from mlx.nn import gelu
import numpy as np

from language import Pace

CLS, SEP, MASK, UNKNOWN = 101, 102, 103, 100
LEFT = 24
RIGHT = 16
FLOOR = -9.0
TINY = 1e-12
PACE = 1  # 每幾層送出一次運算


class Encoder:
    """以 MLX 量化權重執行的中文 BERT，輸入另加每個音節的讀音向量。"""

    def check(self):
        """計算途中呼叫，可引發例外來放棄計算。由 CommitRanker 換成實際的檢查。"""

    def __init__(self, path):
        self.w, meta = mx.load(str(path), return_metadata=True)
        self.opts = dict(bits=int(meta['bits']), group_size=int(meta['group']))
        mx.eval(*self.w.values())

    def linear(self, name, x):
        w = self.w
        return mx.quantized_matmul(x, w[name+'.w'], w[name+'.s'], w[name+'.z'], **self.opts) + w[name+'.b']

    def norm(self, name, x):
        return mx.fast.layer_norm(x, self.w[name+'.g'], self.w[name+'.b'], 1e-12)

    def embed(self, name, ids):
        return mx.dequantize(*(self.w[name+'.'+key][ids] for key in ('w', 's', 'z')), **self.opts)

    def logits(self, ids, readings, rows, columns):
        """只投影指定位置。讀音 0 代表沒有讀音的位置。"""
        batch, width = ids.shape
        sound = self.embed('readings', readings) * (readings > 0)[..., None]
        x = self.norm('embed', self.embed('words', ids) + self.w['positions'][:width] + sound)
        pace = Pace(PACE, self.check)
        for layer in range(12):
            name = f'{layer}.'
            qkv = self.linear(name+'qkv', x).reshape(batch, width, 3, 12, 64)
            q, k, v = [y.squeeze(2).transpose(0, 2, 1, 3) for y in mx.split(qkv, 3, axis=2)]
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            attn = attn.transpose(0, 2, 1, 3).reshape(batch, width, 768)
            # 末層注意力後只保留指定位置，後續各位置互不影響。
            if layer == 11:
                x, attn = x[rows, columns], attn[rows, columns]
            x = self.norm(name+'attn_norm', x + self.linear(name+'attn', attn))
            x = self.norm(name+'out_norm', x + self.linear(name+'out', gelu(self.linear(name+'ff', x))))
            pace(layer + 1, x)
        x = self.norm('mlm_norm', gelu(self.linear('mlm', x)))
        return self.linear('words', x).astype(mx.float32)


class SyllableContext:
    """遮住的音節只看讀音，其餘位置同時看讀音及目前的字。左文和右文只看字。"""

    def __init__(self, model, vocabulary, readings, singles):
        self.model = Encoder(model)
        self.vocab = {token: i for i, token in enumerate(vocabulary.read_text().rstrip('\n').split('\n'))}
        self.readings = {reading: i for i, reading in enumerate(readings) if reading}
        self.size = len(readings)
        if (self.model.w['readings.w'].shape[0] != 2 * self.size
                or self.model.w['words.w'].shape[0] != len(self.vocab)
                or [self.vocab.get(token) for token in ('[UNK]', '[CLS]', '[SEP]', '[MASK]')]
                != [UNKNOWN, CLS, SEP, MASK]):
            raise ValueError('讀音語境模型與分詞表或讀音表不符')
        self.choices = {}
        for reading, words in singles.items():
            known = sorted((self.vocab[word], word) for word in words if word in self.vocab)
            tokens, chars = zip(*known) if known else ((), tuple(sorted(words)))
            self.choices[reading] = np.array(tokens, dtype=np.int32), chars

    def warm(self):
        self.posterior('', [next(iter(self.readings))])

    def distribution(self, reading, logits):
        tokens, chars = self.choices[reading]
        # 模型字表都沒有這個讀音的字時，不偏好任何一個。
        values = logits[tokens].astype(np.float64) if len(tokens) else np.zeros(len(chars))
        values -= np.logaddexp.reduce(values)
        return dict(zip(chars, values.tolist()))

    def outside(self, text):
        return [self.vocab.get(char.lower(), UNKNOWN) for char in text]

    def infer(self, left, right, readings, texts, positions):
        """texts 的每列以 None 表示遮住的位置，positions 為各列要計算的位置。"""
        context = [CLS, *self.outside(left.replace(' ', '')[-LEFT:])]
        after = [*self.outside(right.replace(' ', '')[:RIGHT]), SEP]
        first = len(context)
        sounds = [self.readings.get(reading, 0) for reading in readings]
        ids = [[*context, *(MASK if char is None else self.vocab.get(char, UNKNOWN) for char in text), *after]
               for text in texts]
        # 遮住與看得見的位置各用一組讀音向量。
        spoken = [[0] * first + [sound + self.size if sound and char is not None else sound
                                 for sound, char in zip(sounds, text)] + [0] * len(after) for text in texts]
        rows = [row for row, columns in enumerate(positions) for _ in columns]
        columns = [first + column for columns in positions for column in columns]
        logits = np.array(self.model.logits(*map(mx.array, (ids, spoken, rows, columns))))
        values = iter(logits)
        return [[self.distribution(readings[column], next(values)) for column in columns] for columns in positions]

    def posterior(self, left, readings, fixed=None, right=''):
        """整句同時遮住。fixed 為只接受原組字的位置。讀音沒有合法單字時傳回 None。"""
        fixed = fixed or {}
        free = [i for i in range(len(readings)) if i not in fixed]
        if any(readings[i] not in self.choices for i in free):
            return None
        if not free:
            return [{fixed[i]: 0.0} for i in range(len(readings))]
        text = [fixed.get(i) for i in range(len(readings))]
        answers = iter(self.infer(left, right, readings, [text], [free])[0])
        return [{fixed[i]: 0.0} if i in fixed else next(answers) for i in range(len(readings))]

    def look(self, left, readings, words, free, right=''):
        """看得見整個候選時，各候選在 free 各位置的預測。"""
        return self.infer(left, right, readings, words, [free] * len(words)) if words and free else [[]] * len(words)

    def visible(self, left, readings, words, fixed=(), seen=None, right=''):
        """看得見整個候選時的預測總分。seen 為已算過的候選及其預測。"""
        free = [i for i in range(len(readings)) if i not in fixed]
        rows = dict(seen or {})
        unseen = [word for word in words if word not in rows]
        rows.update(zip(unseen, self.look(left, readings, unseen, free, right)))
        return [total(rows[word], [word[i] for i in free]) for word in words]


def average(distributions):
    """合併多個候選在各位置的預測機率。"""
    count = len(distributions)
    return [{char: math.log(sum(math.exp(row[char]) for row in rows) / count + TINY) for char in rows[0]}
            for rows in zip(*distributions)]


def total(rows, text):
    return sum(max(row.get(char, FLOOR), FLOOR) for row, char in zip(rows, text))
