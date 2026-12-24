"""依整句讀音和前後文字，計算每個音節合法漢字的機率。"""
import mlx.core as mx
from mlx.nn import gelu
import numpy as np

CLS, SEP, MASK, UNKNOWN = 101, 102, 103, 100
LEFT = 24
FLOOR = -9.0
PACE = 2  # 每算完幾層就釋放中間結果


class Encoder:
    """以 MLX 量化權重執行的中文 BERT，輸入另加每個音節的讀音向量。"""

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
            if layer % PACE == PACE - 1:
                mx.eval(x)
        x = self.norm('mlm_norm', gelu(self.linear('mlm', x)))
        return self.linear('words', x).astype(mx.float32)


class SyllableContext:
    """遮住的音節只看讀音，其餘位置同時看讀音及目前的字。左文只看字。"""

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

    def infer(self, left, readings, texts, positions):
        """texts 的每列以 None 表示遮住的位置，positions 為各列要計算的位置。"""
        context = [CLS, *(self.vocab.get(char.lower(), UNKNOWN) for char in left[-LEFT:])]
        first = len(context)
        sounds = [self.readings.get(reading, 0) for reading in readings]
        ids = [[*context, *(MASK if char is None else self.vocab.get(char, UNKNOWN) for char in text), SEP]
               for text in texts]
        # 遮住與看得見的位置各用一組讀音向量。
        spoken = [[0] * first + [sound + self.size if sound and char is not None else sound
                                 for sound, char in zip(sounds, text)] + [0] for text in texts]
        rows = [row for row, columns in enumerate(positions) for _ in columns]
        columns = [first + column for columns in positions for column in columns]
        logits = np.array(self.model.logits(*map(mx.array, (ids, spoken, rows, columns))))
        values = iter(logits)
        return [[self.distribution(readings[column], next(values)) for column in columns] for columns in positions]

    def posterior(self, left, readings, fixed=None):
        """整句同時遮住。fixed 為只接受原組字的位置。讀音沒有合法單字時傳回 None。"""
        fixed = fixed or {}
        free = [i for i in range(len(readings)) if i not in fixed]
        if any(readings[i] not in self.choices for i in free):
            return None
        if not free:
            return [{fixed[i]: 0.0} for i in range(len(readings))]
        text = [fixed.get(i) for i in range(len(readings))]
        answers = iter(self.infer(left, readings, [text], [free])[0])
        return [{fixed[i]: 0.0} if i in fixed else next(answers) for i in range(len(readings))]

    def review(self, left, readings, words, fixed=()):
        """對每個候選傳回兩種總分：逐字遮住第一個候選後的預測，以及看得見整個候選時的預測。"""
        free = [i for i in range(len(readings)) if i not in fixed]
        masked = [[None if i == j else char for j, char in enumerate(words[0])] for i in free]
        results = self.infer(left, readings, [*masked, *words], [[i] for i in free] + [free] * len(words))
        hidden = [row for row, in results[:len(free)]]
        return ([total(hidden, [word[i] for i in free]) for word in words],
                [total(rows, [word[i] for i in free]) for rows, word in zip(results[len(free):], words)])


def total(rows, text):
    return sum(max(row.get(char, FLOOR), FLOOR) for row, char in zip(rows, text))
