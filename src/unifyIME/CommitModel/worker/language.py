"""比較合法文字候選，並在同一左文共用模型快取。"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from itertools import chain
import json
from pathlib import Path
import time

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache
import numpy as np

from lattice import compatible

PROMPT = '以下是一段台灣繁體中文的文字：\n'


def select_cache_rows(cache, indices):
    result = []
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
        result.append(target)
    return result


class CachedCausal:
    def __init__(self, model, tokenizer, prompt):
        self.tokenizer = tokenizer
        self.text = model.language_model if getattr(model, 'model_type', None) == 'qwen3_5' else model
        self.core = self.text.model
        self.project = (self.core.embed_tokens.as_linear
                        if self.text.args.tie_word_embeddings else self.text.lm_head)
        self.prompt = prompt
        self.prefix_ids = self.encode(prompt)
        self.prefix_cache, self.prefix_hidden = self.prefill(self.prefix_ids)
        self.last_left = ''
        self.last_state = self.prefix_cache, self.prefix_hidden
        self.first_logits = None
        self.reused = 0
        self.total = 0

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)['input_ids']

    def prefill(self, ids, cache=None):
        if not ids:
            raise ValueError('語言模型需要至少一個左文 token')
        if cache is None:
            cache = make_prompt_cache(self.text)
            for entry in cache:
                if isinstance(entry, KVCache):
                    entry.step = 64
        hidden = self.core(mx.array([ids]), cache=cache)[:, -1]
        mx.eval(hidden, [entry.state for entry in cache])
        return cache, hidden

    def start(self, left):
        # 候選重排與詞路徑搜尋都從唯讀快照複製各自的狀態，只保留最近一段左文。
        self.total += 1
        if left == self.last_left:
            self.reused += 1
            return self.last_state
        ids = self.encode(self.prompt + left)
        if ids[:len(self.prefix_ids)] != self.prefix_ids:
            state = self.prefill(ids)
        else:
            self.reused += 1
            state = self.prefix_cache, self.prefix_hidden
            if len(ids) > len(self.prefix_ids):
                cache = select_cache_rows(self.prefix_cache, mx.array([0]))
                state = self.prefill(ids[len(self.prefix_ids):], cache)
        self.last_left, self.last_state = left, state
        self.first_logits = None
        return state

    def next_logits(self, hidden):
        if hidden is self.last_state[1]:
            if self.first_logits is None:
                self.first_logits = self.project(hidden).astype(mx.float32)
            return self.first_logits
        return self.project(hidden).astype(mx.float32)

    def scores(self, left, candidates):
        if not candidates:
            return []
        encoded = self.tokenizer(candidates, add_special_tokens=False)['input_ids']
        results = mx.zeros(len(encoded), dtype=mx.float32)
        valid = [(i, candidate) for i, candidate in enumerate(encoded) if candidate]
        if not valid:
            return results.tolist()
        cache, hidden = self.start(left)
        first = self.next_logits(hidden)[0]
        indices = mx.array([i for i, _ in valid])
        results[indices] = first[mx.array([row[0] for _, row in valid])] - mx.logsumexp(first)
        more = [(i, row) for i, row in valid if len(row) > 1]
        if more:
            width = max(len(row) for _, row in more) - 1
            eos = self.tokenizer.eos_token_id
            batch = [row[:-1] + [eos] * (width - len(row) + 1) for _, row in more]
            continuation = select_cache_rows(cache, mx.zeros(len(more), dtype=mx.int32))
            states = self.core(mx.array(batch), cache=continuation)
            locations, positions, targets = map(mx.array, zip(*[
                (j, offset, token)
                for j, (_, row) in enumerate(more)
                for offset, token in enumerate(row[1:])
            ]))
            logits = self.next_logits(states[locations, positions])
            values = mx.take_along_axis(logits, targets[:, None], axis=-1).squeeze(-1)
            values = (values - mx.logsumexp(logits, axis=-1)).tolist()
            sums = []
            cursor = 0
            for _, row in more:
                stop = cursor + len(row) - 1
                sums.append(sum(values[cursor:stop]))
                cursor = stop
            results[mx.array([i for i, _ in more])] += mx.array(sums, dtype=mx.float32)
        return results.tolist()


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


class BoundaryCausal(CachedCausal):
    def __init__(self, model, tokenizer, prompt):
        super().__init__(model, tokenizer, prompt)
        ids = {values[0] for mark in '。！？、，；：…\n'
               if len(values := self.encode(mark)) == 1 and tokenizer.roundtrip(mark) == mark}
        if not ids:
            raise ValueError('分詞器沒有可辨識的單 token 邊界')
        self.end_ids = mx.array(sorted(ids))

    def with_boundary(self, left, texts):
        encoded = self.tokenizer(texts, add_special_tokens=False)['input_ids']
        if not encoded or not all(encoded):
            raise ValueError('邊界計分需要非空候選')
        previous, hidden = self.start(left)
        first = self.next_logits(hidden)[0]
        scores = first[mx.array([row[0] for row in encoded])] - mx.logsumexp(first)
        cache = select_cache_rows(previous, mx.zeros(len(encoded), dtype=mx.int32))
        width = max(map(len, encoded))
        eos = self.tokenizer.eos_token_id
        hidden = self.core(mx.array([row + [eos] * (width - len(row)) for row in encoded]), cache=cache)
        positions = [(i, j) for i, row in enumerate(encoded) for j in range(len(row))]
        rows, offsets, projected = projection_rows(encoded, positions)
        logits = self.next_logits(hidden[rows, offsets])
        total = mx.logsumexp(logits, axis=-1)
        endings, subsequent, shift = [], [], 0
        for row in encoded:
            subsequent.extend((projected[shift+j], token) for j, token in enumerate(row[1:]))
            shift += len(row)
            endings.append(projected[shift - 1])
        endings = mx.array(endings)
        # 一次取出句尾標點的分數，避免複製每個句尾的整張詞表。
        boundary = mx.logsumexp(logits[endings[:, None], self.end_ids], axis=-1) - total[endings]
        if subsequent:
            source, target = map(mx.array, zip(*subsequent))
            # 兩種分數共用同一批投影，取回續字時一併完成句尾分數。
            more = logits[source, target] - total[source]
            mx.eval(more, boundary)
            more = more.tolist()
            additions, start = [], 0
            for row in encoded:
                end = start + len(row) - 1
                additions.append(sum(more[start:end]))
                start = end
            scores += mx.array(additions, dtype=mx.float32)
        else:
            mx.eval(scores, boundary)
        return np.array(scores), np.array(boundary)


def mlx_conditional_scores(model, tokenizer, jobs, batch_size, select_positions=True, separate_tokens=False):
    import mlx.core as mx
    import numpy as np

    eos = tokenizer.eos_token_id
    packed = []
    prefixes = [prefix for prefix, _ in jobs]
    if separate_tokens:
        # 專用模型的訓練條件明確區分提示與原文。保留同樣的 token 邊界。
        for offset in range(0, len(jobs), 2048):
            current = jobs[offset:offset+2048]
            prefix_ids = tokenizer([left for left, _ in current], add_special_tokens=False)['input_ids']
            target_ids = tokenizer([text for _, text in current], add_special_tokens=False)['input_ids']
            for i, (prefix, target) in enumerate(zip(prefix_ids, target_ids)):
                prefix = prefix or [eos]
                packed.append((len(prefix) + len(target) - 1, offset+i, prefix + target, len(prefix) - 1))
    else:
        texts = [prefix + candidate for prefix, (_, candidate) in zip(prefixes, jobs)]
        for offset in range(0, len(jobs), 2048):
            limits = prefixes[offset:offset+2048]
            encoded = tokenizer(texts[offset:offset+2048], add_special_tokens=False, return_offsets_mapping=True)
            for i, (prefix, tokens, spans) in enumerate(zip(limits, encoded['input_ids'], encoded['offset_mapping'])):
                begin = next((j for j, (_, end) in enumerate(spans) if end > len(prefix)), len(tokens))
                packed.append((len(tokens), offset+i, [eos, *tokens], begin))
    packed.sort(key=lambda row: row[0])
    if getattr(model, 'model_type', None) == 'qwen3_5':
        text_model = model.language_model
    else:
        text_model = model
    projection_is_local = getattr(model, 'model_type', None) in ('qwen2', 'qwen3', 'qwen3_5')
    result = [0.0] * len(jobs)
    for offset in range(0, len(jobs), batch_size):
        batch = packed[offset:offset+batch_size]
        width = batch[-1][0] + 1
        ids = mx.array([row[2] + [eos] * (width-len(row[2])) for row in batch])
        # 無效的右側 padding 不會影響前方 token 的因果注意力。
        task = [(i,j,tokens[j+1]) for i, (length, _, tokens, first) in enumerate(batch)
                for j in range(first, length)]
        if not task:
            continue
        locations, positions, projected = projection_rows([row[2] for row in batch],
                                                         ((i, j) for i, j, _ in task))
        targets = mx.array([token for _, _, token in task])
        if select_positions and projection_is_local:
            # 詞表投影逐位置獨立，只對實際需計分的候選位置做完整投影。
            hidden = text_model.model(ids)[locations, positions]
            project = (text_model.model.embed_tokens.as_linear
                       if text_model.args.tie_word_embeddings else text_model.lm_head)
            logits = project(hidden).astype(mx.float32)
        else:
            logits = model(ids)[locations, positions].astype(mx.float32)
        projected = mx.array(projected)
        values = np.array(logits[projected, targets] - mx.logsumexp(logits, axis=-1)[projected])
        cursor = 0
        for length, index, _, first in batch:
            consumed = length-first
            result[index] = float(values[cursor:cursor+consumed].sum())
            cursor += consumed
    return result


def project_eligible(layer, hidden, ids):
    weight = layer.weight[ids]
    if hasattr(layer, 'scales'):
        biases = layer.get('biases')
        logits = mx.quantized_matmul(hidden, weight, layer.scales[ids],
                                     None if biases is None else biases[ids], transpose=True,
                                     group_size=layer.group_size, bits=layer.bits, mode=layer.mode)
    else:
        logits = hidden @ weight.T
    if 'bias' in layer:
        logits += layer.bias[ids]
    return logits.astype(mx.float32)


@dataclass
class PathStep:
    word: str
    score: float
    tokens: int
    parent_cache: list | None
    parent_row: int
    token: int


def merge_previous(paths):
    rows = [path.parent_row for path in paths]
    # 同批產生的候選可直接選列，不必逐層切片再串接。
    parent = paths[0].parent_cache
    if all(path.parent_cache is parent for path in paths):
        return select_cache_rows(parent, mx.array(rows))
    batch_cache = []
    for layer in range(len(parent)):
        states = [path.parent_cache[layer] for path in paths]
        if isinstance(states[0], KVCache):
            offset = states[0].offset
            if any(state.offset != offset for state in states):
                raise ValueError('同組候選的前文位置不一致')
            cache = KVCache()
            cache.step = 64
            keys = mx.concatenate([state.keys[row:row+1, :, :offset, :] for row, state in zip(rows, states)])
            values = mx.concatenate([state.values[row:row+1, :, :offset, :] for row, state in zip(rows, states)])
            cache.state = keys, values, offset
        elif isinstance(states[0], ArraysCache):
            cache = ArraysCache(len(states[0].cache))
            for j in range(len(cache.cache)):
                cache[j] = mx.concatenate([state[j][row:row+1] for row, state in zip(rows, states)])
        else:
            raise ValueError('無法合併的模型快取格式')
        batch_cache.append(cache)
    return batch_cache


def columns_by_span(words):
    spans = defaultdict(list)
    for index in sorted(range(len(words)), key=words.__getitem__):
        spans[len(words[index])].append(index)
    return [np.asarray(indices) for indices in spans.values()]


def shortlist_edges(scores, spans, width):
    selected = []
    for columns in spans:
        if len(columns) <= width:
            selected.append(np.broadcast_to(columns, (len(scores), len(columns))))
        else:
            order = np.argsort(-scores[:, columns], axis=1, kind='stable')[:, :width]
            selected.append(columns[order])
    return selected


class PhraseBeam:
    def __init__(self, causal, dictionary, tokens, width, eligible_projection=False):
        model_path = Path(causal.tokenizer.name_or_path)
        metadata = json.loads((tokens/'summary.json').read_text())
        if hashlib.sha256((model_path/'tokenizer.json').read_bytes()).hexdigest() != metadata['tokenizer_sha256']:
            raise ValueError('模型分詞表與多字 token 索引的版本不一致')
        self.tokens = json.loads((tokens/'index.json').read_text())
        self.dictionary = dictionary
        self.causal = causal
        self.width = width
        self.eligible_projection = eligible_projection
        text = causal.text
        self.head = text.model.embed_tokens if text.args.tie_word_embeddings else text.lm_head
        self.stats = Counter()

    def options(self, readings, posterior, start):
        recognized = {}
        fork, combined = min(start+4, len(readings)), ''
        for end in range(start, fork):
            combined += readings[end]
            for word in self.dictionary.get(combined, {}):
                if (len(word) == end-start+1 and word in self.tokens.get(word[0], {})
                        and compatible(word, readings[start:end+1], self.dictionary.singles)):
                    recognized[word] = self.tokens[word[0]][word]
        first = posterior[start]
        for start_char in first:
            for word, token in self.tokens.get(start_char, {}).items():
                if start+len(word) > fork or word in recognized:
                    continue
                if all(char in posterior[start+j] for j, char in enumerate(word)):
                    recognized[word] = token
        options = [(word, token, sum(posterior[start+i].get(char, -8.0) for i, char in enumerate(word)))
                   for word, token in recognized.items()]
        options.sort(key=lambda item: (-item[2], item[0]))
        return options[:128]

    @staticmethod
    def completed(paths):
        return sorted(paths, key=lambda word: (-paths[word].score, word))

    def ranked(self, left, readings, posterior, deadline=None, *, group_limit=None, keep_completed=False,
               prune_per_parent=False):
        if deadline is not None and time.monotonic() >= deadline:
            self.stats['budget_exhausted'] += 1
            return []
        groups_used = 0
        by_position = [dict() for _ in range(len(readings)+1)]
        original, hidden = self.causal.start(left[-36:])
        by_position[0][''] = PathStep('', 0.0, 0, original, 0, 0)
        for position in range(len(readings)):
            paths = sorted(by_position[position].values(), key=lambda path: (-path.score, path.word))[:self.width]
            by_position[position].clear()
            if not paths:
                continue
            options = self.options(readings, posterior, position)
            if not options:
                continue
            words, ids, contributions = zip(*options)
            spans = columns_by_span(words) if prune_per_parent and not keep_completed and len(words) > self.width else ()
            tokens = mx.array(ids)
            phonetic = mx.array(contributions)
            grouped = defaultdict(list)
            for path in paths:
                grouped[path.tokens].append(path)
            for length, group in grouped.items():
                if ((group_limit is not None and groups_used >= group_limit)
                        or (deadline is not None and time.monotonic() >= deadline)):
                    self.stats['budget_exhausted'] += 1
                    if keep_completed and by_position[-1]:
                        self.stats['completed_before_limit'] += 1
                        return self.completed(by_position[-1])
                    return []
                if length:
                    cache = merge_previous(group)
                    next_hidden = self.causal.core(mx.array([[path.token] for path in group]), cache=cache)[:, -1]
                else:
                    cache, next_hidden = original, hidden
                if self.eligible_projection:
                    relevant = project_eligible(self.head, next_hidden, tokens)
                    log_probabilities = relevant - mx.logsumexp(relevant, axis=-1, keepdims=True)
                else:
                    logits = self.causal.next_logits(next_hidden)
                    log_probabilities = logits[:, tokens] - mx.logsumexp(logits, axis=-1, keepdims=True)
                prefix = mx.array([path.score for path in group])
                scores = np.array(prefix[:, None] + 0.75 * log_probabilities + phonetic[None, :])
                groups_used += 1
                self.stats.update(token_groups=1, token_scores=scores.size)
                shortlisted = shortlist_edges(scores, spans, self.width)
                for i, source in enumerate(group):
                    # 同一條前綴對同一跨度的詞皆不同。排在第 width 名之後的詞不可能進入該終點。
                    edges = chain.from_iterable(block[i] for block in shortlisted) if shortlisted else range(len(words))
                    for j in edges:
                        word = words[j]
                        dest = by_position[position+len(word)]
                        phrase = source.word + word
                        value = float(scores[i, j])
                        previous = dest.get(phrase)
                        if previous is None or value > previous.score:
                            # 已完成的詞只需比較分數，不再以此路徑延伸下一步。
                            parent = None if dest is by_position[-1] else cache
                            dest[phrase] = PathStep(phrase, value, source.tokens+1, parent, i, ids[j])
            # 只保留可能參與後續前幾名的路徑狀態。
            for end in range(position+1, min(position+5, len(by_position))):
                bucket = by_position[end]
                if len(bucket) > self.width:
                    keep = sorted(bucket.values(), key=lambda path: (-path.score, path.word))[:self.width]
                    by_position[end] = {path.word: path for path in keep}
        return self.completed(by_position[-1])
