"""在本機為正式版提供注音排序與讀音校正。"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import mlx.core as mx
from mlx_lm.utils import load_model
import numpy as np
from compact_bpe import CompactBPE

from language import BoundaryCausal, CachedCausal, PhraseBeam, PROMPT, mlx_conditional_scores
from lattice import (CharacterContext, ExistingSpelling, LatticePaths, NativeSpellingProtection,
                     WordContext, compatible, legal_path, lexicon)
from phonetics import ConsensusPronunciation
from phrase_context import PhraseContext
import boundary_context
from reading import ReadingVariantGuard

LIGHT_SCORE_MARGIN = 2 * 0.45 * 0.60
RANKING = (0.25, 0.5, True, 1)
PHRASE_BUDGET_SECONDS = 0.65
NATIVE_MARGIN = 0.12
NATIVE_MAXIMUM_SYLLABLES = 5


def protected_slots(native, readings, first, sources):
    """保護原生、首選路徑及兩個注音模型都同意的字。"""
    if len(native) != len(readings) or not all(sources):
        return ()
    return tuple(i for i, char in enumerate(native)
                 if char == first[i] and all(max(rows[i], key=rows[i].get) == char for rows in sources))


def has_word_at(word, readings, i, lexicon):
    return any(word[a:b] in lexicon.get(''.join(readings[a:b]), {})
               and compatible(word[a:b], readings[a:b], lexicon.singles)
               for a in range(max(i - 7, 0), i + 1)
               for b in range(max(i + 1, a + 2), min(len(word), a + 8) + 1))


def preserves_supported_words(word, native, readings, slots, lexicon):
    return all(word[i] == native[i] or has_word_at(word, readings, i, lexicon) for i in slots)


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


def strong_native(native, first, posterior):
    """原生與詞庫首選一致，每格首選過半且至少為次選的 1.5 倍。"""
    if not native or native != first or len(native) != len(posterior):
        return False
    for char, row in zip(native, posterior):
        value = row.get(char, -math.inf)
        if value < math.log(0.5) or any(v > value - math.log(1.5) for c, v in row.items() if c != char):
            return False
    return True


def covered_with_majority(posterior, candidates):
    """首選組合已存在，所有音節也都涵蓋至少一半的後驗機率。"""
    top = ''.join(max(row, key=row.get) for row in posterior)
    if top not in candidates:
        return False
    for index, row in enumerate(posterior):
        if row[top[index]] >= math.log(0.5):
            continue
        # 同字可能由不同分詞路徑產生，機率只能計入一次。
        represented = {word[index] for word in candidates}
        if math.fsum(math.exp(row[c]) for c in represented if c in row) < 0.5:
            return False
    return True


class CommitRanker:
    def __init__(self, assets, resources):
        # 先完成索引排序，讓後續載入的模型重用暫存空間。
        context = CharacterContext(assets / 'context_counts.bin')
        dictionary = lexicon(resources)
        self.variants = ReadingVariantGuard(assets / 'g2pw-v2',
                                           assets / 'unihan17-variant/Unihan_Variants.txt', dictionary)

        self.decoder = ConsensusPronunciation(assets, dictionary)
        light_path = assets / 'qwen35-tw-ime-08-mlx'
        self.light_tokenizer = CompactBPE(light_path / 'tokenizer.json')
        self.light_tokenizer.eos_token_id = self.light_tokenizer.special[
            json.loads((light_path / 'tokenizer_config.json').read_text())['eos_token']]
        self.lattice = LatticePaths(context, dictionary, 1.15, width=16)
        self.extra = LatticePaths(context, dictionary, 1.15, width=8)
        self.light, _ = load_model(light_path)
        strong_model = assets / 'qwen3-base'
        if strong_model.is_dir():
            self.large, self.large_tokenizer = self.load(strong_model)
        else:
            self.large, self.large_tokenizer = self.light, self.light_tokenizer
        self.boundary = BoundaryCausal(self.light, self.light_tokenizer, PROMPT)
        causal = self.boundary if self.large is self.light else CachedCausal(self.large, self.large_tokenizer, PROMPT)
        self.beam = PhraseBeam(causal, dictionary, assets / 'qwen3-phonetic-phrase-tokens', 6)
        naer = json.loads((assets / 'naer-frequency/compiled.json').read_text())
        self.spelling = ExistingSpelling(naer['unambiguous_variants'])
        self.word_context = WordContext(dictionary, context, naer, self.variants.variants)
        self.native_spelling = NativeSpellingProtection(resources, dictionary, context)
        masked_path = assets / 'masked-context/model.safetensors'
        self.masked = None
        if masked_path.is_file():
            self.load_masked(masked_path, assets / 'unihan17-variant/Unihan_Variants.txt', dictionary)
        self.titles = None
        title_path = assets / 'title-context/titles.bin'
        if self.masked is not None and title_path.is_file():
            try:
                from title_context import TitleContext
                self.titles = TitleContext(title_path, self.word_context, self.masked)
            except (ImportError, OSError, ValueError):
                self.beam.stats['titles_disabled'] += 1
        self.reranker = None
        rank_path = assets / 'homophone-v1/rank.npz'
        if self.masked is not None and rank_path.is_file():
            try:
                from homophone import HomophoneRanker
                self.reranker = HomophoneRanker(rank_path, self.word_context, self.masked)
            except (ImportError, OSError, ValueError):
                self.beam.stats['reranker_disabled'] += 1
        self.phrase_context = (PhraseContext(dictionary, self.masked, self.boundary)
                               if self.reranker is not None else None)
        self.technical = None
        technical_path = assets / 'technical-v1'
        if self.reranker is not None and technical_path.is_dir():
            try:
                from technical_context import TechnicalContext
                self.technical = TechnicalContext(technical_path, self.word_context, self.masked)
            except (ImportError, OSError, ValueError):
                self.beam.stats['technical_disabled'] += 1
        self.reading_context = None
        usage = assets / 'reading-v1/usage.json'
        if self.reranker is not None and usage.is_file():
            try:
                from reading_context import ReadingContext
                self.reading_context = ReadingContext(usage, self.word_context, self.masked, self.variants.model)
            except (ImportError, OSError, ValueError, RecursionError):
                self.beam.stats['reading_context_disabled'] += 1
        self.native_evidence = None
        if self.reranker is not None:
            try:
                from native_evidence import NativeEvidence
                self.native_evidence = NativeEvidence(self.word_context, self.masked, self.native_spelling.usage,
                                                      naer['frequencies'])
            except (ImportError, KeyError, TypeError, ValueError, ArithmeticError):
                self.beam.stats['native_evidence_disabled'] += 1
        self.extensions = None
        if self.native_evidence is not None:
            try:
                from extensions import select
                self.extensions = select
            except ImportError:
                self.beam.stats['extensions_disabled'] += 1
        self.continuation = None
        if self.extensions is not None:
            try:
                from continuation import select
                self.continuation = select
            except ImportError:
                self.beam.stats['continuation_disabled'] += 1
        self.boundary_checks = self.reranker is not None
        self.recent = {}

    def load_masked(self, path, variants, dictionary):
        # 選用權重無法讀取或初始化時，原有排序和讀音校正仍可使用。
        try:
            from masked import MaskedContext
            model = MaskedContext(path, self.variants.model.tokenizer, dictionary.singles, variants)
            model.warm()
            self.masked = model
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError):
            self.masked = None
            self.beam.stats['masked_disabled'] += 1

    @staticmethod
    def load(path):
        # 直接載入本機權重，省去通用載入器額外建立的分詞器與串流解碼器。
        model, _ = load_model(path)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        return model, tokenizer

    def warm(self):
        mlx_conditional_scores(self.light, self.light_tokenizer, [(PROMPT, '輸入法')], 1, separate_tokens=True)
        mlx_conditional_scores(self.large, self.large_tokenizer, [('', '輸入法')], 1)

    def predict_chunk(self, prefix, phones, native):
        # 修改句尾或刪字後重打時，已完成的子句可能不變。只在同一模型程序中
        # 短暫重用完整結果，左文、含聲調讀音與原組字都必須逐一相同。
        key = prefix, tuple(phones), native
        now = time.monotonic()
        while self.recent and next(iter(self.recent.values()))[0] <= now:
            del self.recent[next(iter(self.recent))]
        if key in self.recent:
            self.beam.stats['reused_chunks'] += 1
            return self.recent[key][1]
        posterior = self.decoder.score(prefix, phones, native)
        if posterior is None:
            return None
        stats = self.beam.stats

        # 異常分數的回退和未完成搜尋一樣，只用於當次請求。
        def incomplete():
            return (stats['budget_exhausted'] + stats['stronger_skipped']
                    + stats['extensions_invalid'] + stats['continuation_invalid']
                    + stats['extensions_disabled'] + stats['continuation_disabled'])

        previous = incomplete()
        text = self.decode(prefix, phones, posterior, native)
        # 片語搜尋及異體字校正都可能越過固定詞。若有衝突，整段退回原組字。
        if not self.decoder.permits(text):
            return None
        if text and len(text) == len(phones) and incomplete() == previous:
            if len(self.recent) >= 8:
                del self.recent[next(iter(self.recent))]
            self.recent[key] = (time.monotonic() + 10, text)
        return text

    def collect(self, left, readings, posterior, original):
        started = time.monotonic()
        lattice = self.lattice.ranked(readings, posterior, limit=8, native=original)
        if not lattice:
            word = ''.join(max(row, key=row.get) for row in posterior)
            return {'words': [word], 'menu_size': 1, 'agree': True}
        if len(lattice) == 1 or lattice[0][0] == self.decoder.consensus:
            return {'words': [lattice[0][0]], 'menu_size': 1, 'agree': True}
        if all(self.decoder.sources) and strong_native(original, lattice[0][0], posterior):
            self.beam.stats['native_agreement'] += 1
            return {'words': [original], 'menu_size': 1, 'agree': True}
        base = [word for word, _ in lattice]
        for source in self.decoder.sources:
            if source:
                base.extend(word for word, _ in self.extra.ranked(readings, source, limit=2, native=original))
        base = list(dict.fromkeys(base))
        left = left[-36:]
        cached_scores = self.boundary.with_boundary(left, base)
        baseline = sorted((0.45 * score + 1 / (9 + i) for i, score in enumerate(cached_scores[0].tolist())),
                          reverse=True)
        covered = covered_with_majority(posterior, base)
        skip_search = covered or baseline[0] - baseline[1] > 1.3 + LIGHT_SCORE_MARGIN
        deadline = started + PHRASE_BUDGET_SECONDS
        if skip_search:
            self.beam.stats['beam_skipped_covered' if covered else 'beam_skipped_confident'] += 1
            proposals = []
        else:
            proposals = self.beam.ranked(left, readings, posterior, deadline, prune_per_parent=True)[:4]
            slots = protected_slots(original, readings, base[0], self.decoder.sources)
            if slots:
                accepted = [word for word in proposals if preserves_supported_words(
                    word, original, readings, slots, self.lattice.lex)]
                self.beam.stats['agreement_rejected'] += len(proposals) - len(accepted)
                proposals = accepted
        words = list(dict.fromkeys(base + proposals))
        native = original if len(readings) <= NATIVE_MAXIMUM_SYLLABLES else ''
        if native and native not in words and legal_path(native, readings, posterior, self.lattice.lex):
            words.append(native)
            self.beam.stats['native_candidates_added'] += 1
        priors = [1 / (9 + i) for i in range(len(words))]
        phonetic = [sum(row.get(char, -8.0) for row, char in zip(posterior, word))
                    / len(readings) for word in words]
        if words != base:
            # 量化模型會依批次大小選用不同運算核心；整批重算才能保持分數一致。
            cached_scores = self.boundary.with_boundary(left, words)
        light, boundary = (values.tolist() for values in cached_scores)
        if confident(light, boundary, priors, phonetic, len(base), RANKING):
            self.beam.stats['shared_light'] += 1
        else:
            # 第二次計分只重算兩種排序中仍可能進入決選的詞。
            rough, combined, direct, joint = orders(light, boundary, priors, phonetic, len(base), *RANKING[:3])
            contenders = set()
            for scores, order in ((rough, direct), (combined, joint)):
                floor = scores[order[min(2, len(order) - 1)]] - LIGHT_SCORE_MARGIN
                contenders.update(i for i in order if scores[i] >= floor)
            selected = sorted(contenders)
            values = mlx_conditional_scores(self.light, self.light_tokenizer,
                                            [(PROMPT + left, words[i]) for i in selected],
                                            len(selected), separate_tokens=True)
            for i, score in zip(selected, values):
                light[i] = score
        plain, fused, initial, final = orders(light, boundary, priors, phonetic, len(base), *RANKING[:3])
        indices = stronger_indices(plain, fused, initial, final, len(base), RANKING[3])
        if not indices and plain[initial[0]] - plain[initial[1]] <= 0.9:
            self.beam.stats['stronger_elided'] += 1
        large = []
        if indices and time.monotonic() - started >= PHRASE_BUDGET_SECONDS + 0.35:
            self.beam.stats['stronger_skipped'] += 1
        elif indices:
            self.beam.stats.update(stronger_calls=1, stronger_candidates=len(indices))
            values = mlx_conditional_scores(self.large, self.large_tokenizer,
                                            [(left, words[i]) for i in indices], len(indices))
            large = [0.0] * len(words)
            for index, value in zip(indices, values):
                large[index] = value
        return {'words': words, 'menu_size': len(base), 'agree': False, 'light': light,
                'large': large, 'boundary': boundary, 'priors': priors, 'phonetic': phonetic,
                'fused': fused.tolist()}

    def decode(self, left, phones, posterior, native):
        short_native = native if len(phones) <= NATIVE_MAXIMUM_SYLLABLES else ''
        menu = self.collect(left, phones, posterior, native)
        best = decide(menu, *RANKING)
        if (short_native and short_native != best and not menu['agree'] and short_native in menu['words']
                and native_score_gap(menu, short_native, best, RANKING) < NATIVE_MARGIN):
            self.beam.stats['native_candidate_preserved'] += 1
            best = short_native
        elif (native and native != best and self.spelling.equivalent(native, best)
              and legal_path(native, phones, posterior, self.lattice.lex)):
            self.beam.stats['spelling_preserved'] += 1
            best = native
        else:
            preserved = self.native_spelling.preserve(left, phones, best, native, menu['words'][0])
            if preserved != best:
                self.beam.stats['native_context_preserved'] += 1
                best = preserved
        best, changed = self.variants.adjust(left, phones, best)
        if changed:
            self.beam.stats.update(reading_variant_clauses=1, reading_variant_characters=len(changed))
        protected = set(changed)
        if self.decoder.fixed:
            protected.update(self.decoder.fixed)
        revised = self.word_context.select(best, phones, protected)
        if revised != best:
            self.beam.stats['word_context_adjusted'] += 1
        if self.masked is not None:
            protected.update(i for i, ch in enumerate(best) if ch != revised[i])
            previous = revised
            evidence = {}
            if self.reranker is not None:
                evidence = {i: None for i, (ch, row) in enumerate(zip(revised, posterior))
                            if i not in protected and row.get(ch, 0.) < math.log(0.99)}
            revised = self.apply_mask(left, phones, revised, native, protected, evidence)
            if self.titles is not None and self.masked is not None:
                protected.update(i for i, ch in enumerate(previous) if ch != revised[i])
                revised = self.apply_titles(revised, phones, posterior, protected)
            # 只使用和遮罩計分時相同的子句，避免連鎖改寫已修正的文字。
            if evidence and self.masked is not None and previous == revised:
                revised = self.apply_reranker(revised, phones, left, posterior, evidence)
                if previous == revised and self.phrase_context is not None and self.reranker is not None:
                    revised = self.apply_phrases(revised, phones, left, posterior, protected, evidence)
                    if previous == revised and self.phrase_context is not None and self.technical is not None:
                        revised = self.apply_technical(revised, phones, left, native, posterior, protected, evidence)
                    if previous == revised and self.phrase_context is not None and self.reading_context is not None:
                        revised = self.apply_reading_context(revised, phones, left, posterior, protected, evidence)
                    if previous == revised and self.phrase_context is not None and self.boundary_checks:
                        revised = self.apply_boundaries(revised, phones, left, native, posterior, protected, evidence)
                    if previous == revised and self.boundary_checks and self.native_evidence is not None:
                        revised = self.apply_native_evidence(revised, phones, left, native, posterior,
                                                             protected, evidence, menu)
                        if previous == revised and self.native_evidence is not None and self.extensions is not None:
                            revised = self.apply_extensions(revised, phones, left, native, posterior,
                                                            protected, evidence, menu)
        return revised

    def apply_extensions(self, text, phones, left, native, posterior, protected, evidence, menu):
        stats = self.beam.stats
        cache = {}

        def skipped():
            return (stats['extensions_ambiguous'] + stats['extensions_invalid']
                    + stats['extensions_preserved'] + stats['extensions_tied'])

        blocked = skipped()
        try:
            result = self.extensions(text, phones, left, native, posterior, protected, evidence,
                                     menu, self.native_evidence, stats, cache)
        except (IndexError, KeyError, ArithmeticError, TypeError, ValueError, RuntimeError):
            self.extensions = None
            self.recent.clear()
            self.beam.stats['extensions_disabled'] += 1
            return text
        stats['extensions_checked'] += 1
        if result != text:
            stats['extensions_adjusted'] += 1
            return result
        if self.continuation is None or skipped() != blocked:
            return text
        try:
            result = self.continuation(text, phones, left, native, posterior, protected, evidence,
                                       self.native_evidence, stats, self.light, self.light_tokenizer, cache)
        except (IndexError, KeyError, ArithmeticError, TypeError, ValueError, RuntimeError):
            self.continuation = None
            self.recent.clear()
            stats['continuation_disabled'] += 1
            return text
        stats['continuation_checked'] += 1
        if result != text:
            stats['continuation_adjusted'] += 1
        return result

    def apply_native_evidence(self, text, phones, left, native, posterior, protected, evidence, menu):
        try:
            result = self.native_evidence.select(text, phones, left, native, posterior, protected, evidence, menu)
        except (IndexError, KeyError, ArithmeticError, TypeError, ValueError, RuntimeError):
            self.native_evidence = None
            self.recent.clear()
            self.beam.stats['native_evidence_disabled'] += 1
            return text
        self.beam.stats['native_evidence_checked'] += 1
        if result != text:
            self.beam.stats['native_evidence_adjusted'] += 1
        return result

    def apply_boundaries(self, text, phones, left, native, posterior, protected, evidence):
        try:
            result = boundary_context.select(text, phones, left, native, posterior, protected,
                                             evidence, self.masked, self.word_context)
        except (IndexError, KeyError, ArithmeticError, TypeError, ValueError, RuntimeError):
            self.boundary_checks = False
            self.native_evidence = None
            self.recent.clear()
            self.beam.stats['boundaries_disabled'] += 1
            return text
        self.beam.stats['boundaries_checked'] += 1
        if result != text:
            self.beam.stats['boundaries_adjusted'] += 1
        return result

    def apply_reading_context(self, text, phones, left, posterior, protected, evidence):
        try:
            result = self.reading_context.select(text, phones, left, posterior, protected, evidence)
        except Exception:
            # 選用層也會呼叫 ONNX。模型執行失敗時留在原生送字流程。
            self.reading_context = None
            self.boundary_checks = False
            self.native_evidence = None
            self.recent.clear()
            self.beam.stats['reading_context_disabled'] += 1
            return text
        self.beam.stats['reading_context_checked'] += 1
        if result != text:
            self.beam.stats['reading_context_adjusted'] += 1
        return result

    def apply_technical(self, text, phones, left, native, posterior, protected, evidence):
        try:
            proposal = self.technical.select(text, phones, left, native, posterior, protected, evidence,
                                             self.decoder.sources)
        except (IndexError, KeyError, ArithmeticError, RuntimeError, TypeError, ValueError):
            self.technical = None
            self.boundary_checks = False
            self.native_evidence = None
            self.recent.clear()
            self.beam.stats['technical_disabled'] += 1
            return text
        self.beam.stats['technical_checked'] += 1
        if proposal != text:
            self.beam.stats['technical_adjusted'] += 1
        return proposal

    def apply_phrases(self, text, phones, left, posterior, protected, evidence):
        # 單字與專名步驟未改字時才檢查整詞，避免覆寫先前的選字。
        try:
            proposal = self.phrase_context.select(text, phones, left, posterior, protected, evidence)
        except (IndexError, KeyError, ArithmeticError, RuntimeError, ValueError):
            self.phrase_context = None
            self.reading_context = None
            self.technical = None
            self.boundary_checks = False
            self.native_evidence = None
            self.recent.clear()
            self.beam.stats['phrase_context_disabled'] += 1
            return text
        self.beam.stats['phrase_context_checked'] += 1
        if proposal != text:
            self.beam.stats['phrase_context_adjusted'] += 1
        return proposal

    def apply_reranker(self, text, phones, left, posterior, evidence):
        try:
            proposal = self.reranker.select(text, phones, left, posterior, self.decoder.sources, evidence)
        except (IndexError, KeyError, ArithmeticError, RuntimeError, ValueError):
            self.reranker = None
            self.phrase_context = None
            self.reading_context = None
            self.technical = None
            self.boundary_checks = False
            self.native_evidence = None
            self.recent.clear()
            self.beam.stats['reranker_disabled'] += 1
            return text
        self.beam.stats['reranker_clauses'] += 1
        if proposal != text:
            self.beam.stats['reranker_adjusted'] += 1
        return proposal

    def apply_titles(self, text, phones, posterior, protected):
        try:
            proposal = self.titles.select(text, phones, posterior, protected)
        except (OSError, ValueError, IndexError):
            self.titles.close()
            self.titles = None
            self.recent.clear()
            self.beam.stats['titles_disabled'] += 1
            return text
        self.beam.stats['title_clauses'] += 1
        if proposal != text:
            self.beam.stats['title_adjusted'] += 1
        return proposal

    def apply_mask(self, left, phones, revised, native, protected, evidence):
        positions = self.masked.review_positions(revised, native, self.word_context.count)
        if not positions and not evidence:
            self.beam.stats['masked_skipped'] += 1
            return revised
        skip = protected.union(i for i in range(len(revised)) if i not in positions)
        try:
            proposal = self.masked.select(left, phones, revised, skip,
                                          native=native, dictionary=self.lattice.lex, evidence=evidence)
        except (RuntimeError, ValueError, KeyError, IndexError):
            self.masked = None
            self.phrase_context = None
            self.reading_context = None
            self.technical = None
            self.reranker = None
            self.boundary_checks = False
            self.native_evidence = None
            if self.titles is not None:
                self.titles.close()
                self.titles = None
            self.recent.clear()
            self.beam.stats['masked_disabled'] += 1
            return revised
        self.beam.stats['masked_clauses'] += 1
        if proposal != revised:
            if not self.masked.respects_phrases(revised, native, proposal, phones, self.lattice.lex):
                self.beam.stats['masked_phrase_preserved'] += 1
                return revised
            self.beam.stats['masked_adjusted'] += 1
        return proposal


def orders(light, end, priors, sound, base_size, boundary_weight, phonetic_weight, phrase):
    plain = 0.45*np.asarray(light) + priors
    fused = plain + boundary_weight*np.asarray(end) + phonetic_weight*np.asarray(sound)
    baseline_order = np.argsort(-plain[:base_size], kind='stable')
    fused_order = np.argsort(-fused[:len(light) if phrase else base_size], kind='stable')
    return plain, fused, baseline_order, fused_order


def confident(light, boundary, priors, phonetic, base_size, config):
    plain, fused, baseline, final = orders(light, boundary, priors, phonetic, base_size, *config[:3])
    if plain[baseline[0]] - plain[baseline[1]] <= 0.9 + LIGHT_SCORE_MARGIN:
        return False
    if fused[final[0]] - fused[final[1]] <= 0.9 + LIGHT_SCORE_MARGIN:
        return False
    if final[0] >= base_size:
        advantage = float(fused[final[0]] - fused[baseline[0]])
        return abs(advantage - config[3]) > LIGHT_SCORE_MARGIN
    return True


def stronger_indices(plain, fused, initial, final, base_size, minimum_gain):
    """只在重排能改變決選或原候選回退時呼叫。仍需計分時保留整批與原順序。"""
    direct = plain[initial[0]] - plain[initial[1]] <= 0.9
    first = final[0]
    if fused[first] - fused[final[1]] <= 0.9:
        # 合併排序要重跑。決選也會比較基準候選，保留兩邊的所有入圍者。
        return sorted(set(final[:3]).union(initial[:3] if direct else initial[:1]))
    if not direct or first < base_size:
        return []
    # 額外候選只有未達最小優勢時才會退回基準。每個基準候選都能通過時可略過重排。
    if all(fused[first] - fused[i] >= minimum_gain for i in initial[:3]):
        return []
    return sorted(initial[:3])


def native_score_gap(data, native, chosen, config):
    _, scores, _, _ = orders(data['light'], data['boundary'], data['priors'], data['phonetic'],
                              data['menu_size'], *config[:3])
    return float(scores[data['words'].index(chosen)] - scores[data['words'].index(native)])


def decide(data, boundary_weight, phonetic_weight, phrase, minimum_gain):
    if data['agree']:
        return data['words'][0]
    light, large, end, priors, sound = (np.array(data[key]) for key in
                                         ('light', 'large', 'boundary', 'priors', 'phonetic'))
    base_size = data['menu_size']
    light_gap, fused, baseline_order, order = orders(light, end, priors, sound, base_size,
                                                    boundary_weight, phonetic_weight, phrase)
    baseline = int(baseline_order[0])
    if large.size and light_gap[baseline] - light_gap[baseline_order[1]] <= 0.9:
        finalists = baseline_order[:3]
        baseline = int(finalists[np.argmax((large + 0.35 * light + 3 * priors)[finalists])])
    first, second = order[:2]
    if large.size and fused[first] - fused[second] <= 0.9:
        finalists = order[:3]
        combined = large + 0.35 * light + 3 * priors + boundary_weight * end + phonetic_weight * sound
        first = finalists[np.argmax(combined[finalists])]
        if first >= base_size and combined[first] - combined[baseline] < minimum_gain:
            first = baseline
    elif first >= base_size and fused[first] - fused[baseline] < minimum_gain:
        first = baseline
    return data['words'][first]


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
            if not isinstance(baseline, str) or len(baseline) != len(readings):
                raise ValueError('原組字長度與讀音槽位不一致')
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
    print('commit_model: decisions=' + json.dumps(ranker.beam.stats), file=sys.stderr, flush=True)


def decode_clauses(ranker, left, readings, baseline, clauses):
    completed = 0
    result = ''
    inferred = False
    for start, end in clauses:
        if not completed <= start <= end <= len(readings) or end - start < 3:
            raise ValueError('子句範圍無效')
        result += baseline[completed:start]
        clause = ''
        for first in range(start, end, ranker.decoder.max_slots):
            last = min(end, first + ranker.decoder.max_slots)
            phones = readings[first:last]
            prefix = (left + result + clause)[-64:]
            text = ranker.predict_chunk(prefix, phones, baseline[first:last])
            if not text:
                break
            clause += text
        if len(clause) == end - start:
            width = ranker.decoder.max_slots
            if len(clause) > width:
                clause = preserve_split_words(clause, baseline[start:end], readings[start:end],
                                              width, ranker.lattice.lex)
            result += clause
            inferred = True
        else:
            result += baseline[start:end]
        completed = end
    return result + baseline[completed:] if inferred else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--resources', required=True, type=Path)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    # 同前綴共用投影後，保留較小的 MLX 暫存池，避免長句結束仍佔住過多記憶體。
    mx.set_cache_limit(256 << 20)
    ranker = CommitRanker(args.assets, args.resources)
    ranker.warm()
    serve(ranker, args.profile)


if __name__ == '__main__':
    main()
