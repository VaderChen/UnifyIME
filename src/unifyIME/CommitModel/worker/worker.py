"""在本機為正式版提供注音選字。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
from itertools import accumulate
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import sys
from threading import Thread
import time
from typing import NamedTuple

import mlx.core as mx

from causal_model import load_model
from compact_bpe import CompactBPE
from document import LENGTH, RECALLED, Document
from language import SentenceModel
from lattice import (TONES, CharacterContext, LatticePaths, Lexicon, Search, TitleIndex, compatible, fixed_phrases,
                     legal_path, loosen, recover_tones)
from syllable_context import SyllableContext, average, total

MAXIMUM_SYLLABLES = 24
RANK = 'rank'         # 要求計算最終結果的指令
STOP = 'stop'         # 使用者已改變輸入，放棄正在計算的最終結果
CANDIDATES = 4
LEFT = 250            # 語言模型查看的前文字數
LOOKAHEAD = 24        # 後文字數，例如子句後面的英文和下一個子句
ENOUGH = 8            # 後文已有這麼多字時，再往後打不必重選這個子句
TONELESS = 6          # 聲調未知時，同音字更多，比較較多候選
REREAD = 4            # 聲調未知時，以前幾名為底文重看整句，再搜尋一次補候選
SWAPS = 3             # 第二次重看時，另外以換成其他同音詞的整句為底文
NAMES = 3             # 另外加入比較的同音名稱數
CONFIDENT = 5.0       # 第一名的讀音語境分數領先這麼多時，直接採用
BEHIND = 3.5          # 初步分數落後第一名超過這麼多的候選，不再執行後面的模型
TONELESS_BEHIND = 5.0  # 聲調未知時，重看之後的標準
CLOSE = 2.0           # 其他分數落後第一名超過這麼多時，語言模型幾乎不會改變結果
TONELESS_CLOSE = 4.0  # 剛開始使用時，補聲調的扣分還不準，需要較大的範圍
SEARCH = Search(sound=1.1, margin=10.0, width=8)
TONELESS_SEARCH = Search(sound=0.65, margin=8.0, width=12)  # 整句遮住時，聲調未知的讀音較不可靠
REREAD_SEARCH = Search(sound=1.7, margin=12.0, width=16)    # 重看之後
TONE_PENALTY = 1.25   # 每補一個使用者沒打的聲調扣的分數
# 各項分數的權重，由獨立的開發文章和單句學得，不含測試文章。
WEIGHTS = {
    'language': 0.213,   # 語言模型的整句機率
    'ending': 0.222,     # 語言模型認為候選之後可接標點
    'following': 0.15,   # 後面已有文字時，改看候選之後接上後文的機率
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
    'language': 0.30, 'ending': 0.23, 'following': 0.15, 'sound': 0.01, 'visible': 0.37, 'characters': 0.27,
    'segments': 0.19, 'native': 0.16, 'titles': 0.973, 'phrases': 1.1, 'repeated': 0.64,
}
# 初步結果不執行後面的模型，各項分數的重要程度不同，權重另外學得。
DRAFT_WEIGHTS = {
    'sound': 0.47, 'characters': 0.28, 'segments': 0.21, 'native': 0.19, 'titles': 1.09, 'phrases': 1.23,
    'repeated': 0.85,
}
TONELESS_DRAFT_WEIGHTS = {
    'sound': 0.30, 'characters': 0.49, 'segments': 0.94, 'native': 0.57, 'titles': 1.01, 'phrases': 1.25,
    'repeated': 0.91,
}
# 語言模型計算完成前，候選已檢查過，用這組權重選出途中最好的答案。
CHECK_WEIGHTS = {
    'sound': 0.25, 'characters': 0.26, 'segments': 0.14, 'native': 0.13, 'titles': 1.0, 'phrases': 1.59,
    'repeated': 0.85, 'visible': 0.35,
}
TONELESS_CHECK_WEIGHTS = {
    'sound': 0.12, 'characters': 0.36, 'segments': 0.68, 'native': 0.41, 'titles': 0.89, 'phrases': 1.41,
    'repeated': 0.76, 'visible': 0.51,
}
# 比較同一串按鍵的不同切法時，語言模型相對於詞頻分數的權重，以及句尾可接標點的機率。
SPLIT_LANGUAGE = 0.5
SPLIT_ENDING = 0.25
SPLIT_OMITTED = 4.0   # 使用者一向打全聲調時，切法每需要補一個聲調扣的分數
SPLIT_FOLLOWING = 2   # 切法不同的部分後面至少有這麼多格時，繼續往後打可沿用比較結果
SPLIT_LEAD = 2.0      # 沿用時第一名至少要領先的分數
# mach/thread_policy.h。數值加在一般程序的優先權 31 上，前景應用程式的介面為 47。
THREAD_PRECEDENCE_POLICY = 3
INTERFACE_PRIORITY = 15
# 意思相同、只有字形不同的字。語言模型偏好轉換自簡體文章的字形，不用它決定字形。
SPELLINGS = str.maketrans({char: group[0] for group in (
    '台臺 週周 佔占 佈布 秘祕 姊姐 豔艷 煙菸 污汙 沉沈 群羣 雇僱 鑑鑒 升昇 夥伙 杯盃 線綫 裡裏 著着 為爲 峰峯 啟啓 '
    '眾衆 麵麪 蹟跡 傑杰 吃喫 才纔 嚐嘗').split() for char in group})


def weigh(values, weights):
    """values 為各項分數在每個候選的值，傳回每個候選的加權總分。"""
    return [sum(weights[name] * value for name, value in zip(values, row)) for row in zip(*values.values())]


def leading(scores, margin):
    """落後第一名不超過 margin 的位置。"""
    worst = max(scores) - margin
    return [i for i, score in enumerate(scores) if score >= worst]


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
    LOWEST = 0.8     # 經常省略聲調時的扣分

    def __init__(self, singles):
        self.singles = singles
        self.omitted, self.total = 0.4, 8.0

    @property
    def penalty(self):
        """補一個聲調的扣分，為兩種可能的對數勝算。"""
        return max(self.LOWEST, math.log((self.total - self.omitted) / self.omitted))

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


class Superseded(Exception):
    """使用者已改變輸入，不必再算完。"""


def prioritize_thread():
    """目前的執行緒改用接近應用程式介面的排程優先權。背景程序預設和編譯等工作平分 CPU，電腦忙碌時，
    使用者按 Enter 後會等不到結果。設定失敗時維持原狀。"""
    system = ctypes.CDLL(None)
    system.mach_thread_self.restype = ctypes.c_uint
    system.thread_policy_set(system.mach_thread_self(), THREAD_PRECEDENCE_POLICY,
                             ctypes.byref(ctypes.c_int(INTERFACE_PRIORITY)), 1)


class Requests:
    """在另一個執行緒讀取請求，計算途中也能收到 STOP。"""
    def __init__(self, stream):
        self.lines = SimpleQueue()
        self.received = self.handled = self.stopped = 0
        Thread(target=self.read, args=(stream,), daemon=True).start()

    def read(self, stream):
        prioritize_thread()
        for line in stream:
            if line.strip() == STOP:
                # 只取消先前的請求。
                self.stopped = self.received
            else:
                self.received += 1
                self.lines.put(line)
        self.lines.put(None)

    def __iter__(self):
        while (line := self.lines.get()) is not None:
            self.handled += 1
            yield line

    def check(self):
        if self.stopped >= self.handled:
            raise Superseded

    @property
    def idle(self):
        return self.lines.empty()


class CommitRanker:
    def check(self):
        """在較慢的運算之間呼叫，請求已取消時引發 Superseded。由 serve 換成實際的檢查。"""

    def midway(self, text):
        """計算途中已有比初步結果更好的答案時呼叫。由 decode_clauses 換成實際的回報。"""

    def __init__(self, assets, resources):
        # 先完成索引排序，讓後續載入的模型重用暫存空間。兩份索引同時建立，縮短啟動時間。
        with ThreadPoolExecutor(1) as pool:
            context = pool.submit(CharacterContext, assets / 'context_counts.bin')
            self.dictionary = Lexicon(resources)
            context = context.result()
        self.lattice = LatticePaths(context, self.dictionary)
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
        self.drafts = {}      # 這次請求各子句的初步結果
        self.judged = {}      # 其他切法相對於原切法的語言模型分數
        self.document = Document('', self.lattice)
        self.habit = ToneHabit(self.dictionary.singles)
        # 模型計算到一半也能放棄，新的請求不必等舊的算完。
        self.context.model.check = self.language.check = lambda: self.check()

    def warm(self):
        self.context.warm()
        self.language.scores('', ['輸入法'])

    def prepare(self, left):
        """先讓語言模型讀過前文。同一段組字的前文不變，不必等到使用者按 Enter 才讀。"""
        self.language.start(left[-LEFT:])

    def predict_chunk(self, left, readings, native, right=''):
        known = self.recall(left, readings, native, right)
        if known:
            self.stats['reused'] += 1
            return known
        text = self.decode(left, readings, native, right)
        if text:
            self.remember((left, tuple(readings), native, right), text)
        return text

    def recall(self, left, readings, native, right):
        """打後面的字、修改句尾或刪字後重打時，已完成的子句可能不變。只在同一模型程序中短暫重用完整結果，
        前文、含聲調讀音與原組字都必須逐一相同。後文也要相同，或是只在足夠長之後繼續增加。"""
        now = time.monotonic()
        while self.recent and next(iter(self.recent.values()))[0] <= now:
            del self.recent[next(iter(self.recent))]
        for (*key, following), (_, text) in self.recent.items():
            if key == [left, tuple(readings), native] and (
                    following == right or len(following) >= ENOUGH and right.startswith(following)):
                return text
        return None

    def remember(self, key, text):
        if len(self.recent) >= 8:
            del self.recent[next(iter(self.recent))]
        self.recent[key] = time.monotonic() + 10, text

    def spellings(self, readings, native):
        """傳回要比較的（扣分, 讀音）。使用者可能省略聲調，也可能真的打第一聲，每補一處扣分。"""
        toned = recover_tones(readings, native, self.dictionary)
        added = sum(a != b for a, b in zip(readings, toned))
        return [(0, readings), (TONE_PENALTY * added, toned)] if added else [(0, readings)]

    def draft(self, left, readings, native, right=''):
        """只用讀音語境模型和詞庫搜尋選字。傳回（整句, 是否已是最終答案）。"""
        known = self.recall(left, readings, native, right)
        if known:
            return known, True
        loose = self.loosened(readings)
        text, settled = self.toneless(left, readings, loose, native, False, right) if loose else (None, True)
        if text:
            if settled:
                self.remember((left, tuple(readings), native, right), text)
            return text, settled
        spellings = self.spellings(readings, native)
        found = []
        for penalty, phones in spellings:
            item = self.find(left, phones, native, right=right)
            # 決選沿用同一次搜尋。
            self.searched[left, tuple(phones), native, right] = item
            if item and item.words:
                found.append((penalty, item))
        if not found:
            return None, True
        settled = settled and len(spellings) == 1
        if settled and found[0][1].clear:
            text = found[0][1].words[0]
        else:
            scores, words = zip(*((score - penalty, word) for penalty, item in found
                                  for score, word in zip(self.quick(native, item, DRAFT_WEIGHTS), item.words)))
            text = words[scores.index(max(scores))]
            if not settled or len(leading(scores, BEHIND)) > 1:
                return text, False
        self.stats['confident'] += 1
        self.remember((left, tuple(readings), native, right), text)
        return text, True

    def loosened(self, readings):
        """把沒打的聲調改為未知。使用者一向打全聲調，或沒有其他聲調的字時傳回 None。"""
        singles = self.dictionary.singles
        loose = [reading if singles.get(loosen(reading)) in (None, singles.get(reading)) else loosen(reading)
                 for reading in readings]
        return loose if loose != readings and self.habit.penalty < ToneHabit.SETTLED else None

    def toneless(self, left, readings, loose, native, final, right=''):
        """依前後文同時決定聲調和字。傳回（整句, 是否已是最終答案）。最好的結果不必補聲調時整句為 None，
        改用打出的讀音選字。"""
        def added(found):
            return [self.habit.added(word, readings) for word in found.words]

        def draft(found, penalty):
            return [score - penalty * count for score, count
                    in zip(self.quick(native, found, TONELESS_DRAFT_WEIGHTS), added(found))]

        key = left, tuple(loose), native, right
        found = self.searched.pop(key) if key in self.searched else self.find(left, loose, native, TONELESS, right)
        if not final:
            self.searched[key] = found
        if not found or not found.words:
            return None, True
        penalty = self.habit.penalty
        scores = draft(found, penalty)
        ahead = leading(scores, BEHIND)
        # 還不清楚使用者的習慣時，扣分不可靠。假設使用者經常省略聲調，結果也相同才直接採用。
        settled = len(ahead) == 1 and ahead == leading(draft(found, ToneHabit.LOWEST), BEHIND)
        if final and not settled:
            self.stats['toneless'] += 1
            seen = None
            for found, latest in self.reread(left, loose, native, found, right):
                if seen is None:
                    # 最後一次重看的結果由 scores 回報。
                    scores = draft(found, penalty)
                    self.midway(found.words[scores.index(max(scores))])
                seen = latest
            scores = self.scores(left, loose, native, found.posterior, found.words, found.sounds, found.spans,
                                 found.fixed, False, found.document, True, seen,
                                 [penalty * count for count in added(found)], right)
        text = found.words[scores.index(max(scores))]
        return text if self.habit.added(text, readings) else None, settled

    def reread(self, left, readings, native, found, right=''):
        """整句同時遮住時，相鄰的字無法互相參考。先以前幾名為底文重看整句，再搜尋一次補上候選。同一個詞的字
        全都選錯時，會互相支持，所以第二次改以第一名和其中的詞換成其他同音詞的整句為底文。每次傳回新的候選，
        以及底文各自的預測，決選時不必重算。讀音分數改用重看後的預測。"""
        if found.fixed:
            return
        seen = {}
        hidden = found.posterior
        texts = found.words[:REREAD]
        for last in (False, True):
            if last:
                texts = ranked[:1] + self.lattice.swapped(ranked[0], readings, hidden, native, SWAPS)
            fresh = [word for word in texts if word not in seen]
            if not fresh:
                break
            self.check()
            seen.update(zip(fresh, self.context.look(left, readings, fresh, list(range(len(readings))), right)))
            posterior = average([seen[word] for word in texts])
            ranked = [word for word, _ in self.lattice.ranked(readings, posterior, TONELESS, REREAD_SEARCH, native)]
            words = found.words + [word for word in ranked if word not in found.words]
            found = found._replace(words=words, sounds=[total(posterior, word) for word in words])
            yield found, seen

    def decode(self, left, readings, native, right=''):
        loose = self.loosened(readings)
        text = loose and self.toneless(left, readings, loose, native, True, right)[0]
        if text:
            return text
        spellings = self.spellings(readings, native)
        self.stats['toned'] += len(spellings) > 1
        choices = [(score - penalty, word) for penalty, phones in spellings
                   for score, word in self.choices(left, phones, native, len(spellings) > 1, right)]
        return max(choices, key=lambda item: item[0], default=(0, None))[1]

    def read(self, left):
        """打同一段字時前文不變，沿用已整理的用詞。"""
        if self.document.text != left[-LENGTH:]:
            self.document = Document(left, self.lattice)
        return self.document

    def evidence(self, readings, native, posterior, words, sounds, spans, document):
        """不必執行模型的各項分數。"""
        characters, segments = zip(*(self.lattice.evidence(word, readings, posterior) for word in words))
        phrases, repeated = zip(*(document.agreement(word) for word in words))
        return {'sound': sounds, 'characters': characters, 'segments': segments,
                'native': [word == native for word in words],
                'titles': [self.titles.coverage(word, spans) for word in words],
                'phrases': phrases, 'repeated': repeated}

    def quick(self, native, found, weights):
        """初步結果的分數。"""
        return weigh(self.evidence(found.readings, native, found.posterior, found.words, found.sounds, found.spans,
                                   found.document), weights)

    def find(self, left, readings, native, limit=CANDIDATES, right=''):
        """找出要比較的整句。"""
        fixed = {}
        posterior = self.context.posterior(left, readings, right=right)
        if posterior is None:
            # 有些詞的讀音沒有對應單字。原組字是唯一合法的詞時沿用，其餘位置照常選字。
            fixed = fixed_phrases(readings, native, self.dictionary.singles, self.dictionary)
            if not fixed:
                self.stats['unsupported'] += 1
                return None
            posterior = self.context.posterior(left, readings, fixed, right)
        search = SEARCH if limit == CANDIDATES else TONELESS_SEARCH
        words = [word for word, _ in self.lattice.ranked(readings, posterior, limit, search, native)
                 if all(word[i] == char for i, char in fixed.items())]
        if native not in words and legal_path(native, readings, posterior, self.dictionary):
            words.append(native)
        spans = list(self.titles.spans(readings))
        named = [word for word in self.titles.variants(words[0], spans, NAMES) if word not in words
                 and all(word[i] == char for i, char in fixed.items())] if words else []
        words += named
        document = self.read(left)

        def quick(word):
            return weigh(self.evidence(readings, native, posterior, [word], [total(posterior, word)], spans, document),
                         DRAFT_WEIGHTS if limit == CANDIDATES else TONELESS_DRAFT_WEIGHTS)[0]
        recalled = [word for word in document.variants(words[0], readings, posterior, quick)
                    if word not in words and all(word[i] == char for i, char in fixed.items())] if words else []
        recalled = recalled[:RECALLED]
        words += recalled
        sounds = [total(posterior, word) for word in words]
        clear = not named and not recalled and all(sounds[0] - sound >= CONFIDENT for sound in sounds[1:])
        return Found(readings, words, sounds, posterior, spans, fixed, document, clear)

    def choices(self, left, readings, native, compared, right=''):
        """傳回（分數, 整句）。第一名已明顯領先又不必和其他讀音比較時，不執行後面的模型。"""
        key = left, tuple(readings), native, right
        found = self.searched.pop(key) if key in self.searched else self.find(left, readings, native, right=right)
        if found is None:
            return []
        if found.clear and not compared:
            self.stats['confident'] += 1
            return [(0, word) for word in found.words[:1]]
        self.stats['ranked'] += 1
        return list(zip(self.scores(left, readings, native, found.posterior, found.words, found.sounds, found.spans,
                                    found.fixed, compared, found.document, right=right), found.words))

    def scores(self, left, readings, native, posterior, words, sounds, spans, fixed=(), compared=True, document=None,
               toneless=False, seen=None, penalties=None, right=''):
        """傳回各候選的分數。越後面的模型越慢，每一步先淘汰明顯落後的候選，淘汰的候選為負無限大。只剩一個候選，
        或剩下的只差在字形時，不必執行後面的模型。途中有較好的答案就先回報。
        compared 表示還要和其他讀音的分數比較。"""
        if len(words) == 1 and not compared:
            return [0.0]
        weights = TONELESS_WEIGHTS if toneless else WEIGHTS
        values = self.evidence(readings, native, posterior, words, sounds, spans, document or self.read(left))
        penalties = penalties or [0] * len(words)

        def weighed(weights):
            return [score - penalty for score, penalty in zip(weigh(values, weights), penalties)]

        def report(scores):
            if not compared:
                self.midway(words[kept[scores.index(max(scores))]])

        scores = weighed(TONELESS_DRAFT_WEIGHTS if toneless else DRAFT_WEIGHTS)
        kept = list(range(len(words)))
        report(scores)
        kept = leading(scores, TONELESS_BEHIND if toneless else BEHIND)
        final = [-math.inf] * len(words)
        if len(kept) == 1 and not compared:
            self.stats['settled'] += 1
            final[kept[0]] = 0.0
            return final
        self.check()
        values = {name: [row[i] for i in kept] for name, row in values.items()}
        penalties = [penalties[i] for i in kept]
        values['visible'] = self.context.visible(left, readings, [words[i] for i in kept], fixed, seen, right)
        report(weighed(TONELESS_CHECK_WEIGHTS if toneless else CHECK_WEIGHTS))
        scores = weighed(weights)
        close = leading(scores, TONELESS_CLOSE if toneless else CLOSE)
        scores = [scores[i] for i in close]
        close = [kept[i] for i in close]
        forms = [words[i].translate(SPELLINGS) for i in close]
        best = dict.fromkeys(forms, -math.inf)
        if len(best) == 1 and not compared:
            self.stats['settled'] += 1
            best = {forms[0]: 0.0}
        else:
            self.check()
            after = weights['following' if right else 'ending']
            for form, language, ending in zip(forms, *self.language.scores(left[-LEFT:], [words[i] for i in close],
                                                                           right)):
                best[form] = max(best[form], weights['language'] * language + after * ending)
        for i, score, form in zip(close, scores, forms):
            final[i] = score + best[form]
        return final


class Query(NamedTuple):
    left: str
    splits: list      # 各種切法的（讀音, 原組字, 子句），第一個是原切法
    scores: list      # 各種切法與原切法的詞頻分數差


def parse(line, habit):
    """格式不符時傳回 None。上次請求之後送出的文字用來更新使用習慣。"""
    request = json.loads(line)
    for sent in request.get('committed', ()):
        habit.learn(sent['readings'], sent['units'])
    left = request['left']
    splits, scores = [], []
    for split in [request, *request.get('alternatives', ())]:
        readings = split['readings']
        baseline = split.get('baseline')
        if (not isinstance(baseline, list) or len(baseline) != len(readings)
                or not all(isinstance(x, str) for x in baseline)):
            raise ValueError('原組字與讀音的格數不一致')
        if not (isinstance(left, str) and 1 <= len(readings) <= 96 and all(isinstance(x, str) for x in readings)):
            return None
        splits.append((readings, baseline, split['clauses']))
        scores.append(float(split.get('score', 0)))
    return Query(left, splits, scores)


def serve(ranker, profile):
    """每個請求先以原切法回初步結果，收到 rank 才繼續計算，收到新請求則放棄前一個。有其他切法時，
    挑出切法後先回一次初步結果，再收到 rank 才計算最終結果。初步結果已是最終答案時，直接回最終結果。"""
    def reply(**message):
        print(json.dumps(message, ensure_ascii=False), flush=True)

    def progress(text):
        # 使用者可能正在等，先交出較好的答案，不必等對方回應就繼續計算。
        reply(progress=text)

    reply(ready=True)
    requests = responses = 0
    durations = []
    query = pending = None
    lines = Requests(sys.stdin)
    for line in lines:
        started = time.monotonic() if profile else 0.0
        ranking = line.strip() == RANK
        answer, settled, choice = None, True, 0
        try:
            if ranking:
                found, pending = pending, None
                ranker.check = lines.check
                if found:
                    query, draft, choice = found
                    if len(query.splits) > 1:
                        choice, answer = choose(ranker, query, draft)
                        pending, settled = (Query(query.left, [query.splits[choice]], [0]), answer, choice), False
                    else:
                        answer = decode_clauses(ranker, query.left, *query.splits[0], draft=draft, report=progress)
            else:
                requests += 1
                pending = None
                # 初步結果很快，取消後仍算完，供後續按鍵沿用。
                ranker.check = lambda: None
                query = parse(line, ranker.habit)
                if query:
                    ranker.searched.clear()
                    ranker.drafts.clear()
                    known = known_choice(ranker, query)
                    if known is not None:
                        ranker.stats['split_reused'] += 1
                        query, choice = Query(query.left, [query.splits[known]], [0]), known
                    answer, settled = draft_clauses(ranker, query.left, *query.splits[0])
                    if len(query.splits) > 1:
                        settled = False
                    if len(query.splits) > 1 or choice:
                        answer = answer or ''.join(query.splits[0][1])
                    pending = query, answer, choice
        except Superseded:
            ranker.stats['stopped'] += 1
            answer, settled, choice = None, True, 0
        except (ValueError, KeyError, TypeError):
            answer, settled, choice = None, True, 0
        if profile:
            elapsed = int(1000 * (time.monotonic() - started))
            if ranking and durations:
                durations[-1] += elapsed
            else:
                durations.append(elapsed)
        if settled or answer is None:
            pending = None
            responses += answer is not None
            reply(text=answer, **({'choice': choice} if choice else {}))
            # 使用者可能還在打字，先為這段組字的下一個請求準備。
            if query and answer is not None and lines.idle:
                ranker.prepare(query.left)
        else:
            reply(draft=answer, **({'choice': choice} if choice else {}))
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


def disputes(query):
    """傳回每種其他切法的（左文和到不同之處為止的兩種讀音, 後面相同的格數）。"""
    original = query.splits[0][0]
    for readings, *_ in query.splits[1:]:
        shared = 0
        while shared < min(len(original), len(readings)) and original[-1-shared] == readings[-1-shared]:
            shared += 1
        yield (query.left, tuple(original[:len(original)-shared]), tuple(readings[:len(readings)-shared])), shared


def known_choice(ranker, query):
    """打後面的字時，前面的切法通常已比較過。結果夠明確時沿用，傳回切法的編號，否則傳回 None。"""
    judged = [ranker.judged.get(key) for key, _ in disputes(query)]
    if not judged or None in judged:
        return None
    scores = [0.0, *(language + score for language, score in zip(judged, query.scores[1:]))]
    second, first = sorted(scores)[-2:]
    return scores.index(first) if first - second >= SPLIT_LEAD else None


def omitted_tones(habit, text, readings, baseline, clauses):
    """使用者沒打、但這種切法選出的整句需要的聲調數。"""
    starts = [0, *accumulate(map(len, baseline))]
    return sum(habit.added(text[starts[start]:starts[end]], readings[start:end]) for start, end in clauses)


def choose(ranker, query, draft):
    """同一串按鍵可能有幾種合理的切法，例如「AI能力」和「摸能力」。各自選字後，由語言模型比較整句，
    傳回（切法的編號, 初步結果）。"""
    ranker.stats['split'] += 1
    texts = [draft] + [draft_clauses(ranker, query.left, *split, reuse=True)[0] or ''.join(split[1])
                       for split in query.splits[1:]]
    # 一向打全聲調的人漏打聲調，多半是在打英文，例如「CP值」不是「很值」。
    priors = query.scores
    if ranker.habit.penalty >= ToneHabit.SETTLED:
        priors = [score - SPLIT_OMITTED * omitted_tones(ranker.habit, text, *split)
                  for score, text, split in zip(priors, texts, query.splits)]
    # 使用者通常以小寫輸入英文，但語言模型較常看到縮寫的大寫，兩種寫法取較高的分數。
    forms = [(i, form) for i, text in enumerate(texts) for form in dict.fromkeys((text.upper(), text.lower()))]
    ranker.check()
    scores = [-math.inf] * len(texts)
    for (i, _), language, ending in zip(forms, *ranker.language.scores(query.left[-LEFT:], [form for _, form in forms])):
        scores[i] = max(scores[i], priors[i] + SPLIT_LANGUAGE * language + SPLIT_ENDING * ending)
    for (key, following), score, frequency in zip(disputes(query), scores[1:], query.scores[1:]):
        if following >= SPLIT_FOLLOWING:
            ranker.judged.pop(key, None)
            ranker.judged[key] = score - frequency - scores[0]
            if len(ranker.judged) > 32:
                del ranker.judged[next(iter(ranker.judged))]
    choice = scores.index(max(scores))
    ranker.stats['resplit'] += choice > 0
    return choice, texts[choice]


def draft_clauses(ranker, left, readings, baseline, clauses, reuse=False):
    """傳回（初步結果, 是否已是最終答案）。reuse 表示沿用同一請求中讀音相同的子句，不看前後文的差異。"""
    settled = True

    def predict(left, readings, native, right):
        nonlocal settled
        key = tuple(readings), native
        if reuse and key in ranker.drafts:
            return ranker.drafts[key]
        text, final = ranker.draft(left, readings, native, right)
        ranker.drafts[key] = text
        settled = settled and final
        return text
    return decode_clauses(ranker, left, readings, baseline, clauses, predict), settled


def decode_clauses(ranker, left, readings, baseline, clauses, predict=None, draft='', report=None):
    """baseline 每個讀音一格。中文和標點一字一格，英文詞整段一格，只當作前文。
    report 用來回報途中較好的整句。還沒算到的部分採用初步結果 draft。"""
    def midway(text):
        nonlocal reported
        text = result + clause + text
        text += draft[len(text):]
        if report and text != reported:
            reported = text
            report(text)

    predict = predict or ranker.predict_chunk
    ranker.midway = midway
    reported = draft
    clause = ''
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
            text = predict(prefix, readings[first:last], native[first-start:last-start],
                           ''.join(baseline[last:last+LOOKAHEAD])[:LOOKAHEAD])
            if not text:
                break
            clause += text
        if len(clause) == end - start:
            if len(clause) > MAXIMUM_SYLLABLES:
                clause = preserve_split_words(clause, native, readings[start:end], MAXIMUM_SYLLABLES,
                                              ranker.dictionary)
            result += clause
            clause = ''
            inferred = True
            if end < len(readings):
                midway('')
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
    # 載入模型不急，完成後才提高。
    prioritize_thread()
    serve(ranker, args.profile)


if __name__ == '__main__':
    main()
