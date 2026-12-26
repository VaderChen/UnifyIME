"""在本機為正式版提供注音選字。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import NamedTuple

import mlx.core as mx

from causal_model import load_model
from compact_bpe import CompactBPE
from document import LENGTH, RECALLED, Document
from language import SentenceModel
from lattice import (TONES, CharacterContext, LatticePaths, Lexicon, TitleIndex, compatible, fixed_phrases,
                     legal_path, loosen, recover_tones)
from syllable_context import SyllableContext, average, total

MAXIMUM_SYLLABLES = 24
RANK = 'rank'         # 要求計算最終結果的指令
CANDIDATES = 4
LEFT = 250            # 語言模型查看的前文字數
TONELESS = 6          # 聲調未知時，同音字更多，比較較多候選
REREAD = 4            # 聲調未知時，以前幾名為底文重看整句，再搜尋一次補候選
REREADS = 2           # 重看的次數
NAMES = 3             # 另外加入比較的同音名稱數
CONFIDENT = 5.0       # 第一名的讀音語境分數領先這麼多時，直接採用
CLOSE = 2.5           # 其他分數落後第一名超過這麼多時，語言模型已無法改變結果
TONELESS_CLOSE = 4.0
TONE_PENALTY = 1.25   # 每補一個使用者沒打的聲調扣的分數
# 各項分數的權重，由獨立的開發文章和單句學得，不含測試文章。
WEIGHTS = {
    'language': 0.213,   # 語言模型的整句機率
    'ending': 0.222,     # 語言模型認為候選之後可接標點
    'sound': 0.161,      # 整句遮住時的讀音語境機率
    'visible': 0.255,    # 候選全部看得見時，各字是否仍正確
    'characters': 0.196,  # 一至四字的字元統計
    'segments': 0.114,   # 最佳分詞的詞庫分數
    'native': 0.45,      # 與原生組字相同。0.2 到 0.45 的結果相當，取較高的值保留詞庫的慣用寫法
    'titles': 0.821,     # 百科名稱涵蓋的字數
    'phrases': 1.256,    # 與前文相同的詞
    'repeated': 0.71,    # 與前文相同的字
}
# 聲調未知時，讀音能排除的字較少，改以省略聲調的開發語料學得的權重。
TONELESS_WEIGHTS = {
    'language': 0.30, 'ending': 0.23, 'sound': 0.01, 'visible': 0.37, 'characters': 0.27,
    'segments': 0.19, 'native': 0.16, 'titles': 0.973, 'phrases': 1.1, 'repeated': 0.64,
}
# 意思相同、只有字形不同的字。語言模型偏好轉換自簡體文章的字形，不用它決定字形。
SPELLINGS = str.maketrans({char: group[0] for group in (
    '台臺 週周 佔占 佈布 秘祕 姊姐 豔艷 煙菸 污汙 沉沈 群羣 雇僱 鑑鑒 升昇 夥伙 杯盃 線綫 裡裏 著着 為爲 峰峯 啟啓 '
    '眾衆 麵麪 蹟跡 傑杰 吃喫 才纔 嚐嘗').split() for char in group})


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


class Found(NamedTuple):
    readings: list
    words: list        # 第一個是搜尋的第一名
    sounds: list
    posterior: list
    spans: list
    fixed: dict
    document: Document
    clear: bool        # 第一名明顯領先


class ToneHabit:
    """由已送出的文字估計使用者省略聲調的比例。沒打聲調的音節可能是第一聲，也可能是省略了聲調。
    一向打全聲調的人，幾句之後就不再考慮省略聲調的候選。"""
    SETTLED = 4.0    # 補一個聲調的扣分達到此值時，視為打全聲調

    def __init__(self, singles):
        self.singles = singles
        self.omitted, self.total = 0.4, 8.0

    @property
    def penalty(self):
        """補一個聲調的扣分，為兩種可能的對數勝算。"""
        return max(0.8, math.log((self.total - self.omitted) / self.omitted))

    def added(self, text, readings):
        """使用者沒打、但 text 需要的聲調數。"""
        return sum(reading[-1] not in TONES and char not in self.singles.get(reading, ())
                   for char, reading in zip(text, readings))

    def learn(self, readings, units):
        """units 是每個讀音實際送出的文字，使用者在送出前選過的字也算在內。"""
        for reading, unit in zip(readings, units):
            if reading[-1:] not in TONES and unit in self.singles.get(loosen(reading), ()):
                self.total += 1
                self.omitted += unit not in self.singles.get(reading, ())
        scale = min(1.0, 60 / self.total)
        self.omitted, self.total = self.omitted * scale, self.total * scale


class CommitRanker:
    def __init__(self, assets, resources):
        # 先完成索引排序，讓後續載入的模型重用暫存空間。兩份索引同時建立，縮短啟動時間。
        with ThreadPoolExecutor(1) as pool:
            context = pool.submit(CharacterContext, assets / 'context_counts.bin')
            self.dictionary = Lexicon(resources)
            context = context.result()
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
        self.searched = {}
        self.document = Document('', self.lattice)
        self.habit = ToneHabit(self.dictionary.singles)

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
            self.remember(key, text)
        return text

    def remember(self, key, text):
        if len(self.recent) >= 8:
            del self.recent[next(iter(self.recent))]
        self.recent[key] = time.monotonic() + 10, text

    def spellings(self, readings, native):
        """傳回要比較的（扣分, 讀音）。使用者可能省略聲調，也可能真的打第一聲，每補一處扣分。"""
        toned = recover_tones(readings, native, self.dictionary)
        added = sum(a != b for a, b in zip(readings, toned))
        return [(0, readings), (TONE_PENALTY * added, toned)] if added else [(0, readings)]

    def draft(self, left, readings, native):
        """只用讀音語境模型和詞庫搜尋選字。傳回（整句, 是否已是最終答案）。"""
        key = left, tuple(readings), native
        recent = self.recent.get(key)
        if recent and recent[0] > time.monotonic():
            return recent[1], True
        loose = self.loosened(readings)
        text = loose and self.toneless(left, readings, loose, native, final=False)
        if text:
            return text, False
        spellings = self.spellings(readings, native)
        found = []
        for penalty, phones in spellings:
            item = self.find(left, phones, native)
            # 決選沿用同一次搜尋。
            self.searched[left, tuple(phones), native] = item
            if item and item.words:
                found.append((penalty, item))
        if not found:
            return None, True
        if len(spellings) == 1:
            text, clear = found[0][1].words[0], found[0][1].clear and not loose
            if clear:
                self.stats['confident'] += 1
                self.recent.pop(key, None)
                self.remember(key, text)
            return text, clear

        def quick(penalty, item):
            characters, segments = self.lattice.evidence(item.words[0], item.readings, item.posterior)
            return (WEIGHTS['sound'] * item.sounds[0] + WEIGHTS['characters'] * characters
                    + WEIGHTS['segments'] * segments - penalty)
        return max(found, key=lambda pair: quick(*pair))[1].words[0], False

    def loosened(self, readings):
        """把沒打的聲調改為未知。使用者一向打全聲調，或沒有其他聲調的字時傳回 None。"""
        singles = self.dictionary.singles
        loose = [reading if singles.get(loosen(reading)) in (None, singles.get(reading)) else loosen(reading)
                 for reading in readings]
        return loose if loose != readings and self.habit.penalty < ToneHabit.SETTLED else None

    def toneless(self, left, readings, loose, native, final):
        """依前後文同時決定聲調和字。最好的結果不必補聲調時傳回 None，改用打出的讀音選字。"""
        key = left, tuple(loose), native
        found = self.searched.pop(key) if key in self.searched else self.find(left, loose, native, TONELESS)
        if not final:
            self.searched[key] = found
        if not found or not found.words:
            return None
        seen = None
        if final:
            self.stats['toneless'] += 1
            found, seen = self.reread(left, loose, native, found)
        added = [self.habit.added(word, readings) for word in found.words]
        penalties = [self.habit.penalty * count for count in added]
        if final:
            scores = self.scores(left, loose, native, found.posterior, found.words, found.sounds, found.spans,
                                 found.fixed, False, found.document, TONELESS_WEIGHTS, seen, penalties)
        else:
            quick = self.quick(loose, found.posterior, found.document)
            scores = [quick(word) - penalty for word, penalty in zip(found.words, penalties)]
        _, count, text = max(zip(scores, added, found.words), key=lambda item: item[0])
        return text if count else None

    def reread(self, left, readings, native, found):
        """整句同時遮住時，相鄰的字無法互相參考。以前幾名為底文重看整句，再搜尋一次補上候選，然後以新的
        前幾名再做一次。傳回新的候選，以及底文各自的預測，決選時不必重算。"""
        if found.fixed:
            return found, None
        seen = {}
        best = found.words[:REREAD]
        for _ in range(REREADS):
            fresh = [word for word in best if word not in seen]
            if not fresh:
                break
            seen.update(zip(fresh, self.context.look(left, readings, fresh, list(range(len(readings))))))
            ranked = [word for word, _ in self.lattice.ranked(readings, average([seen[word] for word in best]),
                                                              TONELESS, native)]
            more = [word for word in ranked if word not in found.words]
            found = found._replace(words=found.words + more,
                                   sounds=found.sounds + [total(found.posterior, word) for word in more])
            best = ranked[:REREAD]
        return found, seen

    def decode(self, left, readings, native):
        loose = self.loosened(readings)
        text = loose and self.toneless(left, readings, loose, native, final=True)
        if text:
            return text
        spellings = self.spellings(readings, native)
        self.stats['toned'] += len(spellings) > 1
        choices = [(score - penalty, word) for penalty, phones in spellings
                   for score, word in self.choices(left, phones, native, compared=len(spellings) > 1)]
        return max(choices, key=lambda item: item[0], default=(0, None))[1]

    def read(self, left):
        """打同一段字時前文不變，沿用已整理的用詞。"""
        if self.document.text != left[-LENGTH:]:
            self.document = Document(left, self.lattice)
        return self.document

    def quick(self, readings, posterior, document):
        """不執行模型的粗略分數，只用來挑選前文用詞的候選。"""
        def score(word):
            characters, segments = self.lattice.evidence(word, readings, posterior)
            return (0.3 * total(posterior, word) + WEIGHTS['characters'] * characters + WEIGHTS['segments'] * segments
                    + self.recalled(document.agreement(word)))
        return score

    @staticmethod
    def recalled(agreement):
        phrases, characters = agreement
        return WEIGHTS['phrases'] * phrases + WEIGHTS['repeated'] * characters

    def find(self, left, readings, native, limit=CANDIDATES):
        """找出要比較的整句。"""
        fixed = {}
        posterior = self.context.posterior(left, readings)
        if posterior is None:
            # 有些詞的讀音沒有對應單字。原組字是唯一合法的詞時沿用，其餘位置照常選字。
            fixed = fixed_phrases(readings, native, self.dictionary.singles, self.dictionary)
            if not fixed:
                self.stats['unsupported'] += 1
                return None
            posterior = self.context.posterior(left, readings, fixed)
        words = [word for word, _ in self.lattice.ranked(readings, posterior, limit, native)
                 if all(word[i] == char for i, char in fixed.items())]
        if native not in words and legal_path(native, readings, posterior, self.dictionary):
            words.append(native)
        spans = list(self.titles.spans(readings))
        named = [word for word in self.titles.variants(words[0], spans, NAMES) if word not in words
                 and all(word[i] == char for i, char in fixed.items())] if words else []
        words += named
        document = self.read(left)
        recalled = [word for word in document.variants(words[0], readings, posterior,
                                                       self.quick(readings, posterior, document))
                    if word not in words and all(word[i] == char for i, char in fixed.items())] if words else []
        recalled = recalled[:RECALLED]
        words += recalled
        sounds = [total(posterior, word) for word in words]
        clear = not named and not recalled and all(sounds[0] - sound >= CONFIDENT for sound in sounds[1:])
        return Found(readings, words, sounds, posterior, spans, fixed, document, clear)

    def choices(self, left, readings, native, compared):
        """傳回（分數, 整句）。第一名已明顯領先又不必和其他讀音比較時，不執行後面的模型。"""
        key = left, tuple(readings), native
        found = self.searched.pop(key) if key in self.searched else self.find(left, readings, native)
        if found is None:
            return []
        if found.clear and not compared:
            self.stats['confident'] += 1
            return [(0, word) for word in found.words[:1]]
        self.stats['ranked'] += 1
        return list(zip(self.scores(left, readings, native, found.posterior, found.words, found.sounds, found.spans,
                                    found.fixed, compared, found.document), found.words))

    def scores(self, left, readings, native, posterior, words, sounds, spans, fixed=(), compared=True, document=None,
               weights=WEIGHTS, seen=None, penalties=None):
        """傳回各候選的分數。明顯落後的候選不交給較慢的語言模型，淘汰的候選為負無限大。只剩一個候選，
        或剩下的只差在字形時，也不必執行。
        compared 表示還要和其他讀音的分數比較。"""
        if len(words) == 1 and not compared:
            return [0.0]
        characters, segments = zip(*(self.lattice.evidence(word, readings, posterior) for word in words))
        phrases, repeated = zip(*((document or self.read(left)).agreement(word) for word in words))
        values = {'visible': self.context.visible(left, readings, words, fixed, seen),
                  'characters': characters, 'segments': segments, 'sound': sounds,
                  'titles': [self.titles.coverage(word, spans) for word in words],
                  'native': [word == native for word in words],
                  'phrases': phrases, 'repeated': repeated}
        scores = [sum(weights[name] * row[i] for name, row in values.items()) - penalty
                  for i, penalty in enumerate(penalties or [0] * len(words))]
        worst = max(scores) - (CLOSE if weights is WEIGHTS else TONELESS_CLOSE)
        close = [i for i, score in enumerate(scores) if score >= worst]
        forms = [words[i].translate(SPELLINGS) for i in close]
        best = dict.fromkeys(forms, -math.inf)
        if len(best) == 1 and not compared:
            self.stats['settled'] += 1
            best = {forms[0]: 0.0}
        else:
            for form, language, ending in zip(forms, *self.language.scores(left[-LEFT:], [words[i] for i in close])):
                best[form] = max(best[form], weights['language'] * language + weights['ending'] * ending)
        final = [-math.inf] * len(words)
        for i, form in zip(close, forms):
            final[i] = scores[i] + best[form]
        return final


def parse(line, habit):
    """傳回（左文, 讀音, 原組字, 子句），格式不符時傳回 None。上次請求之後送出的文字用來更新使用習慣。"""
    request = json.loads(line)
    for sent in request.get('committed', ()):
        habit.learn(sent['readings'], sent['units'])
    readings = request['readings']
    left = request['left']
    baseline = request.get('baseline')
    if (not isinstance(baseline, list) or len(baseline) != len(readings)
            or not all(isinstance(x, str) for x in baseline)):
        raise ValueError('原組字與讀音的格數不一致')
    if isinstance(left, str) and 1 <= len(readings) <= 96 and all(isinstance(x, str) for x in readings):
        return left, readings, baseline, request['clauses']


def serve(ranker, profile):
    """每個請求先回初步結果。收到 rank 才計算最終結果，收到新請求則放棄前一個。
    初步結果已是最終答案時，直接回最終結果。"""
    def reply(**message):
        print(json.dumps(message, ensure_ascii=False), flush=True)

    reply(ready=True)
    requests = responses = 0
    durations = []
    pending = None
    for line in sys.stdin:
        started = time.monotonic() if profile else 0.0
        ranking = line.strip() == RANK
        answer, settled = None, True
        try:
            if ranking:
                query, pending = pending, None
                if query:
                    answer = decode_clauses(ranker, *query)
            else:
                requests += 1
                pending = parse(line, ranker.habit)
                if pending:
                    answer, settled = draft_clauses(ranker, *pending)
        except (ValueError, KeyError, TypeError):
            answer, settled = None, True
        if profile:
            elapsed = int(1000 * (time.monotonic() - started))
            if ranking and durations:
                durations[-1] += elapsed
            else:
                durations.append(elapsed)
        if settled or answer is None:
            pending = None
            responses += answer is not None
            reply(text=answer)
        else:
            reply(draft=answer)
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


def draft_clauses(ranker, left, readings, baseline, clauses):
    """傳回（初步結果, 是否已是最終答案）。"""
    ranker.searched.clear()
    settled = True

    def predict(*chunk):
        nonlocal settled
        text, final = ranker.draft(*chunk)
        settled = settled and final
        return text
    return decode_clauses(ranker, left, readings, baseline, clauses, predict), settled


def decode_clauses(ranker, left, readings, baseline, clauses, predict=None):
    """baseline 每個讀音一格。中文和標點一字一格，英文詞整段一格，只當作前文。"""
    predict = predict or ranker.predict_chunk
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
            prefix = (left + result + clause)[-LENGTH:]
            text = predict(prefix, readings[first:last], native[first-start:last-start])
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
