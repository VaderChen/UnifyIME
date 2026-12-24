"""在本機為正式版提供注音選字。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import mlx.core as mx

from causal_model import load_model
from compact_bpe import CompactBPE
from language import SentenceModel
from lattice import (CharacterContext, LatticePaths, Lexicon, TitleIndex, compatible, fixed_phrases, legal_path,
                     recover_tones)
from syllable_context import SyllableContext, total

MAXIMUM_SYLLABLES = 24
CANDIDATES = 4
NAMES = 3             # 另外加入比較的同音名稱數
CONFIDENT = 5.0       # 第一名的讀音語境分數領先這麼多時，直接採用
TONE_PENALTY = 1.25   # 每補一個使用者沒打的聲調扣的分數
# 各項分數的權重，由獨立開發語料學得，不含測試文章。
WEIGHTS = {
    'language': 0.164,   # 語言模型的整句機率
    'ending': 0.314,     # 語言模型認為候選之後可接標點
    'sound': 0.112,      # 整句遮住時的讀音語境機率
    'masked': 0.122,     # 逐字遮住時，其餘文字對該字的支持
    'visible': 0.139,    # 候選全部看得見時，各字是否仍正確
    'characters': 0.130,  # 一至四字的字元統計
    'segments': 0.209,   # 最佳分詞的詞庫分數
    'native': 0.496,     # 與原生組字相同
    'titles': 0.973,     # 百科名稱涵蓋的字數
}


def has_word_at(word, readings, i, lexicon):
    return any(word[a:b] in lexicon.get(''.join(readings[a:b]), {})
               and compatible(word[a:b], readings[a:b], lexicon.singles)
               for a in range(max(i - 7, 0), i + 1)
               for b in range(max(i + 1, a + 2), min(len(word), a + 8) + 1))


def preserve_split_words(text, native, phones, width, lexicon):
    """只修復同一子句內因模型長度上限拆散、且新字沒有其他詞支持的詞。"""
    if len(native) != len(phones) or len(text) != len(phones) or text == native:
        return text
    result = list(text)
    for cut in range(width, len(text), width):
        left, right = cut - 1, cut + 1
        if text[left:right] == native[left:right]:
            continue
        # 兩邊的原詞可以較長，但不能改動切點以外的字，或拆掉模型另選的詞。
        if any(text[i] != native[i] and has_word_at(text, phones, i, lexicon)
               for i in (left, cut)):
            continue
        if any(text[a:left] == native[a:left] and text[right:b] == native[right:b]
               and lexicon.get(''.join(phones[a:b]), {}).get(native[a:b], 0) > 0
               and all(native[i] in lexicon.singles.get(phones[i], ()) for i in range(a, b))
               for a in range(max(cut - 7, 0), cut)
               for b in range(right, min(len(text), a + 8) + 1)):
            result[left:right] = native[left:right]
    return ''.join(result)


class CommitRanker:
    def __init__(self, assets, resources):
        # 先完成索引排序，讓後續載入的模型重用暫存空間。
        context = CharacterContext(assets / 'context_counts.bin')
        self.dictionary = Lexicon(resources)
        self.lattice = LatticePaths(context, self.dictionary, 1.7, width=16)
        self.titles = TitleIndex(assets / 'title-context/titles.bin', self.dictionary.singles)
        model = assets / 'syllable-context'
        readings = json.loads((model / 'readings.json').read_text())
        self.context = SyllableContext(model / 'model.safetensors', model / 'vocab.txt', readings,
                                       self.dictionary.singles)
        path = assets / 'qwen35-tw-ime-08-mlx'
        tokenizer = CompactBPE(path / 'tokenizer.json')
        tokenizer.eos_token_id = tokenizer.special[
            json.loads((path / 'tokenizer_config.json').read_text())['eos_token']]
        self.language = SentenceModel(load_model(path), tokenizer)
        self.stats = Counter()
        self.recent = {}

    def warm(self):
        self.context.warm()
        self.language.scores('', ['輸入法'])

    def predict_chunk(self, left, readings, native):
        # 修改句尾或刪字後重打時，已完成的子句可能不變。只在同一模型程序中
        # 短暫重用完整結果，左文、含聲調讀音與原組字都必須逐一相同。
        key = left, tuple(readings), native
        now = time.monotonic()
        while self.recent and next(iter(self.recent.values()))[0] <= now:
            del self.recent[next(iter(self.recent))]
        if key in self.recent:
            self.stats['reused'] += 1
            return self.recent[key][1]
        text = self.decode(left, readings, native)
        if text:
            if len(self.recent) >= 8:
                del self.recent[next(iter(self.recent))]
            self.recent[key] = now + 10, text
        return text

    def decode(self, left, readings, native):
        toned = recover_tones(readings, native, self.dictionary)
        added = sum(a != b for a, b in zip(readings, toned))
        choices = self.choices(left, readings, native, compared=added > 0)
        if added:
            # 使用者可能省略聲調，也可能真的打第一聲。補好的讀音一起比較，每補一處扣分。
            self.stats['toned'] += 1
            choices += [(score - TONE_PENALTY * added, word)
                        for score, word in self.choices(left, toned, native, compared=True)]
        return max(choices, key=lambda item: item[0], default=(0, None))[1]

    def choices(self, left, readings, native, compared):
        """傳回（分數, 整句）。第一名已明顯領先又不必和其他讀音比較時，不執行後面的模型。"""
        fixed = {}
        posterior = self.context.posterior(left, readings)
        if posterior is None:
            # 有些詞的讀音沒有對應單字。原組字是唯一合法的詞時沿用，其餘位置照常選字。
            fixed = fixed_phrases(readings, native, self.dictionary.singles, self.dictionary)
            if not fixed:
                self.stats['unsupported'] += 1
                return []
            posterior = self.context.posterior(left, readings, fixed)
        words = [word for word, _ in self.lattice.ranked(readings, posterior, CANDIDATES, native)
                 if all(word[i] == char for i, char in fixed.items())]
        if native not in words and legal_path(native, readings, posterior, self.dictionary):
            words.append(native)
        spans = list(self.titles.spans(readings))
        named = [word for word in self.titles.variants(words[0], spans, NAMES) if word not in words
                 and all(word[i] == char for i, char in fixed.items())] if words else []
        words += named
        sounds = [total(posterior, word) for word in words]
        if not compared and not named and all(sounds[0] - sound >= CONFIDENT for sound in sounds[1:]):
            self.stats['confident'] += 1
            return [(0, word) for word in words[:1]]
        self.stats['ranked'] += 1
        return list(zip(self.scores(left, readings, native, posterior, words, sounds, spans, fixed), words))

    def scores(self, left, readings, native, posterior, words, sounds, spans, fixed=()):
        language, ending = self.language.scores(left[-36:], words)
        masked, visible = self.context.review(left, readings, words, fixed)
        characters, segments = zip(*(self.lattice.evidence(word, readings, posterior) for word in words))
        values = {'language': language, 'ending': ending, 'masked': masked, 'visible': visible,
                  'characters': characters, 'segments': segments,
                  'sound': sounds,
                  'titles': [self.titles.coverage(word, spans) for word in words],
                  'native': [word == native for word in words]}
        return [sum(weight * values[name][i] for name, weight in WEIGHTS.items()) for i in range(len(words))]


def serve(ranker, profile):
    print('{"ready":true}', flush=True)
    requests = responses = 0
    durations = []
    for line in sys.stdin:
        started = time.monotonic() if profile else 0.0
        requests += 1
        answer = None
        try:
            request = json.loads(line)
            readings = request['readings']
            left = request['left']
            baseline = request.get('baseline')
            if (not isinstance(baseline, list) or len(baseline) != len(readings)
                    or not all(isinstance(x, str) for x in baseline)):
                raise ValueError('原組字與讀音的格數不一致')
            if isinstance(left, str) and 1 <= len(readings) <= 96 and all(isinstance(x, str) for x in readings):
                answer = decode_clauses(ranker, left, readings, baseline, request['clauses'])
        except (ValueError,KeyError,TypeError):
            pass
        responses += answer is not None
        if profile:
            durations.append(int(1000*(time.monotonic()-started)))
        print(json.dumps({'text':answer},ensure_ascii=False),flush=True)
    if not profile:
        return
    print(f'commit_model: responses={responses}/{requests}', file=sys.stderr, flush=True)
    if durations:
        durations.sort()
        last = len(durations) - 1
        stats = {'p50_ms': durations[last//2], 'p95_ms': durations[(95*last+99)//100],
                 'max_ms': durations[-1], 'over_2s': sum(value > 2000 for value in durations)}
        print('commit_model: timings=' + json.dumps(stats), file=sys.stderr, flush=True)
    print('commit_model: decisions=' + json.dumps(ranker.stats), file=sys.stderr, flush=True)


def decode_clauses(ranker, left, readings, baseline, clauses):
    """baseline 每個讀音一格。中文和標點一字一格，英文詞整段一格，只當作前文。"""
    completed = 0
    result = ''
    inferred = False
    for start, end in clauses:
        if not completed <= start < end <= len(readings):
            raise ValueError('子句範圍無效')
        native = ''.join(baseline[start:end])
        if len(native) != end - start:
            raise ValueError('子句每格須為一個字')
        result += ''.join(baseline[completed:start])
        clause = ''
        for first in range(start, end, MAXIMUM_SYLLABLES):
            last = min(end, first + MAXIMUM_SYLLABLES)
            prefix = (left + result + clause)[-64:]
            text = ranker.predict_chunk(prefix, readings[first:last], native[first-start:last-start])
            if not text:
                break
            clause += text
        if len(clause) == end - start:
            if len(clause) > MAXIMUM_SYLLABLES:
                clause = preserve_split_words(clause, native, readings[start:end], MAXIMUM_SYLLABLES,
                                              ranker.dictionary)
            result += clause
            inferred = True
        else:
            result += native
        completed = end
    return result + ''.join(baseline[completed:]) if inferred else None


def limit_memory():
    """須在第一次使用 GPU 前呼叫。只影響暫存空間何時歸還，不影響計算結果。"""
    # 每批指令執行完才會釋放中間結果。縮短批次可避免整個模型的中間狀態同時存在。
    os.environ.setdefault('MLX_MAX_OPS_PER_BUFFER', '10')
    mx.set_cache_limit(32 << 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--resources', required=True, type=Path)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    limit_memory()
    ranker = CommitRanker(args.assets, args.resources)
    ranker.warm()
    serve(ranker, args.profile)


if __name__ == '__main__':
    main()
