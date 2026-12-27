"""以語言模型比較候選，並在同一左文共用模型快取。"""
import mlx.core as mx

from causal_model import ArraysCache, KVCache, create_attention_mask, create_ssm_mask, make_prompt_cache

PROMPT = '以下是一段台灣繁體中文的文字：\n'
PACE = 1  # 每幾層送出一次運算
FOLLOWING = 8  # 接續後文時計算的 token 數
RECENT = 2  # 保留幾段左文的狀態


class Pace:
    """連續送出運算，但最多只讓兩段同時存在。GPU 不必等待下一段，中間結果也能及早釋放。
    check 在兩段之間呼叫，可引發例外來放棄其餘運算。"""

    def __init__(self, layers, check=None):
        self.layers = layers
        self.check = check
        self.previous = None

    def __call__(self, index, value):
        if index % self.layers:
            return
        mx.async_eval(value)
        if self.previous is not None:
            mx.eval(self.previous)
        self.previous = value
        if self.check:
            self.check()


def select_cache_rows(cache, indices):
    """逐層複製指定的列。呼叫端用到哪一層才複製哪一層。"""
    for source in cache:
        if isinstance(source, KVCache):
            target = KVCache()
            target.step = 64
            keys, values, offset = source.state
            target.state = (mx.take(keys[..., :offset, :], indices, axis=0),
                            mx.take(values[..., :offset, :], indices, axis=0), offset)
        elif isinstance(source, ArraysCache):
            target = ArraysCache(len(source.cache))
            arrays, left_padding, lengths = source.state
            target.state = ([None if array is None else mx.take(array, indices, axis=0) for array in arrays],
                            None if left_padding is None else mx.take(left_padding, indices, axis=0),
                            None if lengths is None else mx.take(lengths, indices, axis=0))
        else:
            raise ValueError(f'不支援的模型快取：{type(source).__name__}')
        yield target


def projection_rows(tokens, positions):
    # 因果注意力中，前綴完全相同的位置共用詞表投影。避免複製投影後的大型矩陣。
    positions = list(positions)
    unique = {}
    rows, offsets, projection = [], [], []
    for row, offset in positions:
        prefix = tuple(tokens[row][:offset + 1])
        index = unique.get(prefix)
        if index is None:
            index = len(rows)
            unique[prefix] = index
            rows.append(row)
            offsets.append(offset)
        projection.append(index)
    if len(rows) < 32:
        # 小批次保留原投影尺寸，避免切換量化核心造成分數偏差。
        rows, offsets = zip(*positions)
        projection = list(range(len(rows)))
    return mx.array(rows), mx.array(offsets), projection


class SentenceModel:
    def check(self):
        """比較候選的途中呼叫，可引發例外來放棄計算。由 CommitRanker 換成實際的檢查。"""

    def __init__(self, model, tokenizer):
        self.tokenizer = tokenizer
        self.text = model.language_model if getattr(model, 'model_type', None) == 'qwen3_5' else model
        self.core = self.text.model
        self.project = (self.core.embed_tokens.as_linear
                        if self.text.args.tie_word_embeddings else self.text.lm_head)
        ids = {values[0] for mark in '。！？、，；：…\n'
               if len(values := self.encode(mark)) == 1 and tokenizer.roundtrip(mark) == mark}
        if not ids:
            raise ValueError('分詞器沒有可辨識的單 token 邊界')
        self.end_ids = mx.array(sorted(ids))
        self.prefix_ids = self.encode(PROMPT)
        self.prefix = self.prefill(self.prefix_ids)
        self.recent = {}      # 最近幾段左文的狀態

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)['input_ids']

    def forward(self, ids, cache, check=None):
        """與原模型的前向計算相同，但分段執行，不讓各層的中間結果和狀態複本同時存在。"""
        hidden = self.core.embed_tokens(mx.array(ids))
        pace = Pace(PACE, check)
        for index, (layer, entry) in enumerate(zip(self.core.layers, cache), 1):
            create_mask = create_ssm_mask if getattr(layer, 'is_linear', False) else create_attention_mask
            hidden = layer(hidden, mask=create_mask(hidden, entry), cache=entry)
            pace(index, hidden)
        return self.core.norm(hidden)

    def prefill(self, ids, cache=None):
        if cache is None:
            cache = make_prompt_cache(self.text)
            for entry in cache:
                if isinstance(entry, KVCache):
                    entry.step = 64
        hidden = self.forward([ids], cache)[:, -1]
        mx.eval(hidden, [entry.state for entry in cache])
        return cache, hidden

    def start(self, left):
        # 計分只從唯讀快照複製狀態。同一段組字的各子句左文不同，保留最近用過的幾段。左文通常會重複使用，
        # 計算途中不放棄。
        state = self.recent.pop(left, None)
        if state is None:
            if len(self.recent) >= RECENT:
                del self.recent[next(iter(self.recent))]
            ids = self.encode(PROMPT + left)
            size = len(self.prefix_ids)
            if ids[:size] != self.prefix_ids:
                state = self.prefill(ids)
            elif len(ids) == size:
                state = self.prefix
            else:
                state = self.prefill(ids[size:], list(select_cache_rows(self.prefix[0], mx.array([0]))))
        self.recent[left] = state
        return state

    def logits(self, hidden):
        return self.project(hidden).astype(mx.float32)

    def scores(self, left, texts, right=''):
        """傳回每個候選的對數機率，以及候選之後接上 right 的對數機率。沒有 right 時為接標點的對數機率。"""
        encoded = self.tokenizer(texts, add_special_tokens=False)['input_ids']
        if not encoded or not all(encoded):
            raise ValueError('語言模型計分需要非空候選')
        sizes = [len(row) for row in encoded]
        following = self.encode(right)[:FOLLOWING] if right else []
        encoded = [row + following for row in encoded]
        cache, hidden = self.start(left)
        first = self.logits(hidden)[0]
        first -= mx.logsumexp(first)
        width = max(map(len, encoded))
        eos = self.tokenizer.eos_token_id
        # 各列從同一左文延伸，算完就不再需要狀態。
        hidden = self.forward([row + [eos] * (width - len(row)) for row in encoded],
                              select_cache_rows(cache, mx.zeros(len(encoded), dtype=mx.int32)), self.check)
        positions = [(i, j) for i, row in enumerate(encoded) for j in range(len(row))]
        rows, offsets, projected = projection_rows(encoded, positions)
        logits = self.logits(hidden[rows, offsets])
        total = mx.logsumexp(logits, axis=-1)
        projected = mx.array(projected)
        targets = mx.array([token for row in encoded for token in [*row[1:], eos]])
        steps = logits[projected, targets] - total[projected]
        first = first[mx.array([row[0] for row in encoded])]
        if not following:
            # 一次取出句尾標點的分數，避免複製每個句尾的整張詞表。
            ends = projected[mx.array([sum(sizes[:i+1]) - 1 for i in range(len(sizes))])]
            endings = mx.logsumexp(logits[ends[:, None], self.end_ids], axis=-1) - total[ends]
            mx.eval(first, steps, endings)
            endings = endings.tolist()
        else:
            mx.eval(first, steps)
            endings = []
        steps = iter(steps.tolist())
        results = []
        for score, size, row in zip(first.tolist(), sizes, encoded):
            # 每列最後一步是補位，不計入候選分數。
            values = [next(steps) for _ in row][:-1]
            results.append(score + sum(values[:size-1]))
            if following:
                endings.append(sum(values[size-1:]))
        return results, endings
