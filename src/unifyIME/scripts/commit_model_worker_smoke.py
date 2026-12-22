#!/usr/bin/env python3
"""用本機模型執行環境執行。測試採合成資料，無須下載權重。"""
import json
import math
from collections import Counter
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CommitModel/worker'))
import boundary_context as layer
import compact_bpe
from lattice import CharacterContext, Lexicon
from phonetics import combine_posteriors


class WorkerSpeedSmoke(unittest.TestCase):
    def test_phrase_scores_share_rows_and_normalize_over_all_tokens(self):
        import mlx.core as mx
        from phrase_context import PhraseContext
        # 三句只差中間一字。遮掉中間字時，三句都使用同一列的不同目標。
        data = np.random.default_rng(42).normal(size=(7, 128)).astype(np.float32)
        data[:, -1] += 7  # 非候選字仍影響正規化。
        logits = mx.array(data)
        vocab = {c: i for i, c in enumerate('甲乙丙丁戊')}
        masked = SimpleNamespace(vocab=vocab, logits=Mock(return_value=logits))
        options = [(0., '甲丁丙', (1,), 0, 3), (0., '甲戊丙', (1,), 0, 3)]
        actual = PhraseContext(None, masked, None).scores('甲乙丙', '', options)
        ids, positions = masked.logits.call_args.args
        self.assertEqual(ids.shape, (7, 5))
        self.assertEqual(positions.tolist(), [1, 2, 3, 1, 3, 1, 3])
        old = np.asarray(logits - mx.logsumexp(logits, axis=1, keepdims=True))
        expected = []
        for target, row in [(3, 3), (4, 5)]:
            direct = -float(old[1, 1]) + float(old[1, target])
            edge = -float(old[0, 0]) - float(old[2, 2]) + float(old[row, 0]) + float(old[row+1, 2])
            expected.append((direct, edge))
        np.testing.assert_array_equal(actual, expected)

    def test_masked_full_partial_empty_and_split_batch(self):
        import mlx.core as mx
        from masked import MaskedContext
        ctx = MaskedContext.__new__(MaskedContext)
        ctx.vocab, ctx.allowed = {'甲': 0, '乙': 1}, {'a': {0: '甲', 1: '乙'}}
        ctx.choose = lambda *args: '乙'
        for size, changed, keep in [(17, {0, 4, 16}, range(17)), (5, {1, 4}, [2, 4]),
                                    (3, {0, 1, 2}, []), (4, set(), [])]:
            table = np.zeros((size, 10), dtype=np.float32)
            table[list(changed), 1] = 5.
            table[:, 2] = -np.arange(size)
            ctx.logits = lambda ids, pos: mx.array(table[np.asarray(pos) - 1])
            evidence = dict.fromkeys(keep)
            protected = {0} if size == 17 else set()
            result = ctx.select('', ['a'] * size, '甲' * size, protected, evidence=evidence)
            self.assertEqual(result, ''.join('乙' if i in changed - protected else '甲' for i in range(size)))
            for i in keep:
                np.testing.assert_array_equal(evidence[i], table[i])
                self.assertEqual(evidence[i].dtype, np.float32)

    def test_complete_beam_releases_only_terminal_cache(self):
        import mlx.core as mx
        from language import PhraseBeam
        beam = PhraseBeam.__new__(PhraseBeam)
        beam.width, beam.stats, beam.eligible_projection = 2, Counter(), False
        beam.causal = SimpleNamespace(start=lambda left: ([object()], mx.zeros((1, 2))),
                                      core=lambda ids, cache: mx.zeros((len(ids), 1, 2)),
                                      next_logits=lambda hidden: mx.zeros((len(hidden), 5)))
        beam.options = lambda phones, post, i: ([('甲乙', 1, 0.), ('甲', 2, 0.)] if not i
                                                else [('乙', 3, -5.), ('丁', 4, 0.)])

        def merge(paths):
            self.assertTrue(all(p.parent_cache for p in paths))
            return [object()]

        def complete(paths):
            self.assertTrue(all(p.parent_cache is None for p in paths.values()))
            return PhraseBeam.completed(paths)

        beam.completed = complete
        with patch('language.merge_previous', side_effect=merge) as calls:
            self.assertEqual(beam.ranked('', ['a', 'b'], []), ['甲乙', '甲丁'])
            self.assertEqual(beam.ranked('', ['a', 'b'], [], group_limit=1, keep_completed=True), ['甲乙'])
            self.assertEqual(calls.call_count, 1)

    def test_boundary_scores_with_and_without_continuation(self):
        import mlx.core as mx
        from language import BoundaryCausal
        ranker = BoundaryCausal.__new__(BoundaryCausal)
        ranker.start = lambda left: ([], mx.array([[0]]))
        ranker.core = lambda ids, cache: ids[:, :, None]
        ranker.next_logits = lambda hidden: mx.zeros((len(hidden), 8), dtype=mx.float32)
        ranker.end_ids = mx.array([6, 7])
        for rows in ([[1], [2]], [[1], [2, 3, 4], [2, 5]]):
            ranker.tokenizer = Mock(eos_token_id=0, return_value={'input_ids': rows})
            scores, endings = ranker.with_boundary('', ['甲'] * len(rows))
            one = -mx.logsumexp(mx.zeros((8,), dtype=mx.float32))
            col = -mx.logsumexp(mx.zeros((sum(map(len, rows)), 8), dtype=mx.float32), axis=-1)
            end = mx.logsumexp(mx.zeros((len(rows), 2), dtype=mx.float32), axis=-1) + col[:len(rows)]
            extra = mx.array([sum([col[0].item()] * (len(row)-1)) for row in rows], dtype=mx.float32)
            np.testing.assert_array_equal(scores, np.asarray(one + extra))
            np.testing.assert_array_equal(endings, np.asarray(end))


class RerankSmoke(unittest.TestCase):
    def plan(self, plain, joint, n):
        from worker import stronger_indices
        plain, joint = np.array(plain), np.array(joint)
        return stronger_indices(plain, joint, np.argsort(-plain[:n], kind='stable'),
                                np.argsort(-joint, kind='stable'), n, 1.)

    def test_clear_original_ignores_initial_tie(self):
        self.assertEqual(self.plan([0., 0.], [1., 0.], 2), [])
        self.assertEqual(self.plan([0., 0.], [0., 1.], 2), [])
        self.assertEqual(self.plan([0., 0.], [math.nextafter(.9, 1.), 0.], 2), [])

    def test_full_batch_when_joint_margin_is_equal(self):
        self.assertEqual(self.plan([1., 1.], [0., .9], 2), [0, 1])
        self.assertEqual(self.plan([1., .9, .8, .7, .6, .5], [0., 0., 0., 1., 2., 2.], 6),
                         [0, 1, 2, 3, 4, 5])
        self.assertEqual(self.plan([10., 2., 1., 0.], [0., 2., 2., 1.], 4), [0, 1, 2, 3])

    def test_external_candidate_has_to_beat_every_baseline(self):
        self.assertEqual(self.plan([0., 0., 0., 0.], [-1., -1., 0., 1.], 3), [])
        self.assertEqual(self.plan([0., 0., 0., 0.], [-1., -1., 0., math.nextafter(1., 0.)], 3),
                         [0, 1, 2])
        self.assertEqual(self.plan([0., 0., 0., 0., 0.], [-1., -1., -1., 0., .98], 4), [])

    def test_equivalence_to_unpruned_decision(self):
        from worker import RANKING, decide, orders, stronger_indices
        rng = np.random.default_rng(831)
        for n in range(2, 10):
            for b in range(2, n+1):
                for trial in range(12):
                    data = dict(words=list(range(n)), menu_size=b, agree=False, priors=[1/(9+i) for i in range(n)])
                    for key in ('light', 'boundary', 'phonetic'):
                        data[key] = rng.normal(0., 3., n).tolist()
                    a, f, x, y = orders(data['light'], data['boundary'], data['priors'], data['phonetic'],
                                        b, *RANKING[:3])
                    old = set(x[:3]) if a[x[0]]-a[x[1]] <= .9 else set()
                    if f[y[0]]-f[y[1]] <= .9:
                        old.update(y[:3])
                        old.add(x[0])
                    selected = stronger_indices(a, f, x, y, b, RANKING[3])
                    self.assertIn(selected, [sorted(old), []])
                    data['large'] = [rng.normal() if i in old else 0. for i in range(n)] if old else []
                    revised = data if selected else dict(data, large=[])
                    self.assertEqual(decide(data, *RANKING), decide(revised, *RANKING))


class NativeEvidenceSmoke(unittest.TestCase):
    def setUp(self):
        from masked import MaskedContext
        self.text = '甲乙丙丁'
        self.native = '戊乙丙丁'
        self.ph = ('ㄅ', 'ㄆ', 'ㄇ', 'ㄈ')
        self.vocab = {'ㄅㄆ': {'戊乙'}}
        self.table = {'ㄅ': set('甲戊己庚辛'), 'ㄆ': {'乙'}, 'ㄇ': {'丙'}, 'ㄈ': {'丁'}}
        self.words = SimpleNamespace(lexicon=SimpleNamespace(singles=self.table, get=self.vocab.get), aliases={}, count={}.get)
        self.mask = MaskedContext.__new__(MaskedContext)
        with tempfile.TemporaryDirectory() as path:
            path = Path(path) / 'variants.txt'
            path.write_text('U+7532\tkTraditionalVariant\tU+7532 U+620A U+5E9A\n'
                            'U+7532\tkSemanticVariant\tU+5DF1 U+8F9B\n'
                            'U+5E9A\tkZVariant\tU+7532\n'
                            'U+8F9B\tkTraditionalVariant\tU+7532\n')
            self.mask._load_variants(self.table, path)
        self.freq = {'戊乙': 4.4}
        self.usage = {'戊乙': 8}

    def choose(self, fixed=(), left=''):
        from native_evidence import NativeEvidence
        engine = NativeEvidence(self.words, self.mask, self.usage, self.freq)
        return engine.select(self.text, self.ph, left, self.native, [{} for _ in self.ph], set(fixed), {}, {'agree': True})

    def test_related_orthography_and_protection(self):
        self.assertEqual(self.mask.form_peers, {('甲', '戊'), ('戊', '甲')})
        self.assertNotIn(('甲', '庚'), self.mask.form_peers)
        self.assertEqual(self.choose(), self.native)
        self.assertEqual(self.choose(fixed=[0]), self.text)
        self.assertEqual(self.choose(left='甲，'), self.text)
        self.assertEqual(self.choose(fixed=[1]), self.native)
        self.mask.simplified.add('戊')
        self.assertEqual(self.choose(), self.text)

    def test_no_change_on_missing_or_mismatched_inputs(self):
        initial = self.native
        for self.native in (None, self.text, '', '戊乙丙', '庚乙丙丁', '辛乙丙丁'):
            self.assertEqual(self.choose(), self.text)
        self.native = initial
        self.table['ㄅ'].discard('戊')
        self.assertEqual(self.choose(), self.text)

    def test_dual_usage_and_exact_phone(self):
        self.usage['戊乙'] = 3
        self.assertEqual(self.choose(), self.text)
        self.usage['戊乙'] = 4
        self.assertEqual(self.choose(), self.native)
        self.vocab['ㄅˊㄆ'] = self.vocab.pop('ㄅㄆ')
        self.assertEqual(self.choose(), self.text)
        self.vocab['ㄅㄆ'] = self.vocab.pop('ㄅˊㄆ')
        self.freq.clear()
        self.assertEqual(self.choose(), self.text)

    def test_no_change_when_original_is_attested_without_dictionary_entry(self):
        self.freq['甲乙'] = 1.
        self.assertEqual(self.choose(), self.text)
        self.freq.pop('甲乙')
        self.usage['甲乙'] = 1
        self.assertEqual(self.choose(), self.text)

    def test_existing_form_is_preserved_even_for_strong_native(self):
        self.vocab['ㄅㄆ'].add('甲乙')
        self.freq['戊乙'] = 99.
        self.usage['戊乙'] = 10000
        self.assertEqual(self.choose(), self.text)

    def test_preserve_long_words_and_aliases(self):
        self.vocab['ㄅㄆㄇ'] = {'甲乙丙', '戊乙丙'}
        self.assertEqual(self.choose(), self.text)
        del self.vocab['ㄅㄆㄇ']
        for source, dest in [('甲', '戊'), ('甲乙', '戊乙'), ('甲乙丙', '戊乙丙')]:
            self.words.aliases = {source: dest}
            self.assertEqual(self.choose(), self.text)

    def test_scoring_failure_clears_cache(self):
        from worker import CommitRanker
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.native_evidence = Mock()
        ranker.native_evidence.select.side_effect = ValueError('詞表讀取失敗')
        ranker.beam = Mock(stats=Counter())
        ranker.recent = {'舊結果': 1}
        value = ranker.apply_native_evidence(self.text, self.ph, '', self.native, [], set(), {}, {'agree': True})
        self.assertEqual(value, self.text)
        self.assertIsNone(ranker.native_evidence)
        self.assertFalse(ranker.recent)
        self.assertEqual(ranker.beam.stats['native_evidence_disabled'], 1)

    def compare(self, ch='壬', *, masked=2., tone=1., words=(), near=True, lead=False,
                fixed=(), left='', native=None, duplicate=False):
        from native_evidence import NativeEvidence
        self.table['ㄅ'].add('壬')
        self.words.count = lambda word: int(word in words)
        self.mask.allowed = {'ㄅ': {0: '甲', 1: ch, 2: '庚'}}
        post = [{'甲': 0., ch: tone, '庚': tone if duplicate else -1.}, {}, {}, {}]
        new = ch + self.text[1:]
        menu = dict(agree=False, words=[self.text, new], fused=[1., 0. if near else -0.01],
                    phonetic=[1., 2. if lead else 1.])
        model = NativeEvidence(self.words, self.mask, self.usage, self.freq)
        return model.select(self.text, self.ph, left, native or self.text, post, set(fixed),
                            {0: [0., masked, -1.]}, menu)

    def test_meaning_requires_both_unique_winners_and_native(self):
        alt = '己乙丙丁'
        self.assertIn(('甲', '己'), self.mask.meaning_peers)
        self.assertEqual(self.compare('己', native=alt), alt)
        self.assertEqual(self.compare('己', native=alt, duplicate=True), self.text)
        self.assertEqual(self.compare('己', native=alt, tone=.99), self.text)
        self.assertEqual(self.compare('己', native=alt, left='甲'), self.text)
        self.assertEqual(self.compare('己', words=[alt]), self.text)
        self.assertEqual(self.compare('庚', native='庚乙丙丁', words=['庚乙丙丁']), self.text)

    def test_fail_closed_on_nonfinite_or_guarded_scores(self):
        self.assertEqual(self.compare(masked=float('nan'), words=['壬乙丙']), self.text)
        self.assertEqual(self.compare(tone=float('inf'), words=['壬乙丙']), self.text)
        self.assertEqual(self.compare(fixed=[0], words=['壬乙丙']), self.text)
        self.assertEqual(self.compare(native=self.native, words=['壬乙丙']), self.text)
        self.vocab['ㄅㄆ'].add('甲乙')
        self.assertEqual(self.compare(words=['壬乙丙']), self.text)
        self.vocab['ㄅㄆ'].add('壬乙')
        self.assertEqual(self.compare(words=['壬乙丙']), '壬乙丙丁')
        self.vocab['ㄅㄆㄇ'] = {'甲乙丙', '壬乙丙'}
        self.assertEqual(self.compare(words=['壬乙丙']), self.text)

    def test_only_near_rival_or_strongest_phonetic_word(self):
        self.assertEqual(self.compare(words=['壬乙丙']), '壬乙丙丁')
        self.assertEqual(self.compare(words=['壬乙丙', self.text]), self.text)
        self.assertEqual(self.compare(words=['壬乙丙'], near=False), self.text)
        self.assertEqual(self.compare(words=['壬乙'], near=False, lead=True), self.text)
        self.vocab['ㄅㄆ'].add('壬乙')
        self.assertEqual(self.compare(words=['壬乙'], near=False, lead=True), '壬乙丙丁')
        self.assertEqual(self.compare(words=['壬乙'], near=False), self.text)
        self.assertEqual(self.compare(), '壬乙丙丁')

    def test_no_rewrite_of_equivalent_word_spellings(self):
        self.vocab['ㄅㄆ'] = {'甲乙', '壬乙', '己乙'}
        self.assertEqual(self.compare(words=['壬乙丙']), '壬乙丙丁')
        for alias in ({'甲乙': '壬乙'}, {'壬乙': '甲乙'}, {'甲乙': '庚乙', '壬乙': '庚乙'},
                      {'甲乙丙': '壬乙丙'}):
            self.words.aliases = alias
            self.assertEqual(self.compare(words=['壬乙丙']), self.text)
        self.words.aliases = {'甲乙': '己乙'}
        self.assertEqual(self.compare('己', native='己乙丙丁'), self.text)

    def test_left_context_and_confidence_floor(self):
        self.assertEqual(self.compare(words=['壬乙']), '壬乙丙丁')
        self.assertEqual(self.compare(words=['壬乙'], left='丙'), self.text)
        self.assertEqual(self.compare(words=['丙壬乙'], left='丙', tone=-.5), '壬乙丙丁')
        self.assertEqual(self.compare(words=['丙壬乙'], left='丙', tone=-1.), self.text)
        self.assertEqual(self.compare(words=['壬乙丙'], tone=.2, masked=.79), self.text)


class ExtensionsSmoke(unittest.TestCase):
    def setUp(self):
        from native_evidence import NativeEvidence
        self.text = '甲乙丙丁戊'
        self.phones = ('ㄅ', 'ㄆ', 'ㄇ', 'ㄈ', 'ㄉ')
        self.table = {p: {c} for p, c in zip(self.phones, self.text)}
        self.table['ㄆ'].update('己庚')
        self.table['ㄈ'].add('辛')
        self.table['ㄇ'].add('壬')
        self.vocab = {}
        self.usage = SimpleNamespace(aliases={}, lexicon=SimpleNamespace(get=self.vocab.get, singles=self.table),
                                     count=lambda word: 0)
        self.mask = SimpleNamespace(allowed={'ㄆ': {0: '乙', 1: '己', 2: '庚'}, 'ㄈ': {0: '丁', 1: '辛'},
                                             'ㄇ': {0: '丙', 1: '壬'}}, variant={}, simplified=set(),
                                    meaning_peers=set(), form_peers=set())
        self.guard = NativeEvidence(self.usage, self.mask, {}, {})
        self.menu = {'words': [self.text]}
        self.stats = Counter()
        self.post = [{}, {'乙': -.5, '己': -1., '庚': -4.}, {}, {}, {}]
        self.ev = {1: np.array([0., 1.5, -2.])}
        self.nearby = {-1: 1., 1: 1., 2: .5}
        self.alt = '甲己丙丁戊'

    def choose(self, *, fixed=(), native=None, left=''):
        import extensions
        with patch.object(extensions, 'neighbors', return_value=self.nearby):
            return extensions.select(self.text, self.phones, left, native or self.text, self.post, set(fixed),
                                     self.ev, self.menu, self.guard, self.stats)

    def test_missing_path_and_unambiguous_mask_winner(self):
        self.assertEqual(self.choose(), self.alt)
        self.menu['words'].append(self.alt)
        self.assertEqual(self.choose(), self.text)
        self.ev[1][1] = 3.
        self.assertEqual(self.choose(), self.alt)
        self.ev[1][2] = 3.
        self.assertEqual(self.choose(), self.text)
        self.assertEqual(self.stats['extensions_compared'], 2)

    def test_preserve_manual_spelling_repeat_and_reading(self):
        self.assertEqual(self.choose(fixed=[1]), self.text)
        self.assertEqual(self.choose(left='甲乙'), self.text)
        self.assertEqual(self.choose(native='甲'), self.text)
        self.mask.simplified.add('己')
        self.assertEqual(self.choose(), self.text)
        self.mask.simplified.clear()
        self.guard.aliases['甲乙'] = '甲己'
        self.assertEqual(self.choose(), self.text)
        self.guard.aliases.clear()
        self.table['ㄆ'].remove('己')
        self.assertEqual(self.choose(), self.text)
        self.assertEqual(self.stats['extensions_compared'], 0)

    def test_protect_overlap_and_long_word(self):
        self.ev[1][1] = 3.
        self.vocab.update({'ㄅㄆ': {'甲乙', '甲己'}, 'ㄆㄇ': {'乙丙'}})
        self.assertEqual(self.choose(), self.text)
        self.vocab['ㄆㄇ'].add('己丙')
        self.assertEqual(self.choose(), self.alt)
        self.vocab['ㄅㄆㄇ'] = {'甲乙丙', '甲己丙'}
        self.assertEqual(self.choose(), self.text)

    def test_semantic_and_direct_relation_are_separate(self):
        self.mask.variant['乙'] = {'己'}
        self.assertEqual(self.choose(native=self.alt), self.text)
        self.mask.meaning_peers.add(('乙', '己'))
        self.assertEqual(self.choose(native=self.alt), self.alt)
        self.assertEqual(self.choose(), self.alt)
        self.nearby[2] = -.25
        self.assertEqual(self.choose(), self.text)
        self.assertEqual(self.choose(native=self.alt), self.alt)

    def test_no_data_ties_and_nonfinite_values(self):
        self.nearby.clear()
        self.assertEqual(self.choose(), self.text)
        self.nearby[1] = 5.
        self.ev[1][1] = float('nan')
        self.assertEqual(self.choose(), self.text)
        self.ev[1][1] = 4.
        self.post[1]['己'] = float('inf')
        self.assertEqual(self.choose(), self.text)
        self.assertEqual(self.stats['extensions_compared'], 1)

    def test_multiple_positions_and_work_limit(self):
        self.post[3] = {'丁': -.5, '辛': -1.}
        self.ev[3] = np.array([0., 3.])
        self.assertEqual(self.choose(), self.text)
        self.post[2] = {'丙': -.5, '壬': -1.}
        self.ev[2] = np.array([0., 3.])
        self.assertEqual(self.choose(), self.text)
        self.assertEqual(self.stats['extensions_tied'], 1)
        self.assertEqual(self.stats['extensions_ambiguous'], 1)
        self.assertEqual(self.stats['extensions_compared'], 2)

    def test_attention_requires_support_from_neighbors(self):
        from extensions import _supported
        self.assertFalse(_supported({1: -1., 2: 5.}, (True, False, False), 5.))
        self.assertFalse(_supported({-1: 2., 1: -1., 2: -.5}, (False, False, True), 3.))
        self.assertFalse(_supported({1: 4., 2: 0.}, (False, True, False), 1.))
        self.assertTrue(_supported({1: 2., 2: 2.}, (False, True, False), 0.))
        self.assertTrue(_supported({1: 2., 2: 0.}, (False, False, True), 1.))
        self.assertFalse(_supported({1: 2., 2: 0.}, (False, False, True), .99))

    def test_extension_failure_retains_prior_result(self):
        from worker import CommitRanker
        subject = CommitRanker.__new__(CommitRanker)
        subject.extensions = Mock(side_effect=RuntimeError('合成評分異常'))
        subject.native_evidence = self.guard
        subject.recent = {'前一筆': 1}
        subject.beam = SimpleNamespace(stats=Counter())
        result = subject.apply_extensions(self.text, self.phones, '', self.text, self.post, set(), self.ev, self.menu)
        self.assertEqual(result, self.text)
        self.assertIsNone(subject.extensions)
        self.assertIs(subject.native_evidence, self.guard)
        self.assertEqual(subject.beam.stats['extensions_disabled'], 1)
        self.assertFalse(subject.recent)

    def test_native_needs_positive_right_support(self):
        for scores in ({-1: 4.}, {-1: 4., 1: -1.}, {-1: 2., 1: 0.}):
            self.nearby = scores
            self.assertEqual(self.choose(), self.text)
        self.nearby = {1: 2.}
        self.assertEqual(self.choose(), self.alt)
        self.nearby = {-1: 4.}
        self.assertEqual(self.choose(native=self.alt), self.alt)

    def follow(self, *, fixed=(), left='', native=None, score=(0., 2.), cache=None, empty=1., blank=0.):
        import continuation
        with patch('extensions.neighbors', return_value=self.nearby) as n, \
             patch.object(continuation, '_conditional', return_value=(*score, blank)), \
             patch.object(continuation, '_mask_gaps', side_effect=lambda *a: [empty]*len(a[-1])):
            result = continuation.select(self.text, self.phones, left, native or self.text,
                                         self.post, fixed, self.ev, self.guard, self.stats, None, None, cache or {})
            self.calls = n.call_count
            return result

    def test_continuation_requires_both_scores_and_context(self):
        self.assertEqual(self.follow(), self.alt)
        self.assertEqual(self.follow(score=(0., 1.)), self.text)
        self.post[1]['己'] = -1.5
        self.assertEqual(self.follow(native=self.alt), self.text)
        self.assertEqual(self.follow(), self.alt)
        self.post[1]['己'] = -1.
        self.nearby = {-1: 4., 1: 1., 2: -1.}
        self.assertEqual(self.follow(), self.text)

    def test_continuation_same_reading_and_protected_words(self):
        self.assertEqual(self.follow(fixed={1}), self.text)
        self.assertEqual(self.follow(left='乙'), self.text)
        self.assertEqual(self.follow(left='己'), self.text)
        self.table['ㄆ'].remove('己')
        self.assertEqual(self.follow(), self.text)
        self.table['ㄆ'].add('己')
        self.vocab['ㄅㄆ'] = {'甲乙'}
        self.assertEqual(self.follow(), self.text)
        self.vocab.clear()
        self.guard.aliases['甲乙'] = '甲己'
        self.assertEqual(self.follow(), self.text)

    def test_continuation_reuses_only_this_positions_scores(self):
        self.assertEqual(self.follow(cache={(1, '己'): self.nearby}), self.alt)
        self.assertEqual(self.calls, 0)
        self.assertEqual(self.stats['continuation_reused'], 1)
        self.assertEqual(self.follow(cache={(1, '庚'): self.nearby}), self.alt)
        self.assertEqual(self.calls, 1)

    def test_continuation_atomically_rejects_ambiguity_and_invalid_scores(self):
        self.post[1]['庚'] = -1.
        self.ev[1][2] = 1.5
        self.assertEqual(self.follow(), self.text)
        self.assertEqual(self.stats['continuation_ambiguous'], 1)
        for val in (math.nan, math.inf, -math.inf):
            for ch in '己庚':
                self.assertEqual(self.follow(cache={(1, ch): {1: val}}), self.text)
            self.assertEqual(self.follow(score=(val, 2.)), self.text)
        self.assertEqual(self.stats['continuation_invalid'], 9)
        self.post[2] = {'丙': -.6, '壬': -.8}
        self.ev[2] = np.array([0., .5])
        self.assertEqual(self.follow(), self.text)
        self.assertEqual(self.calls, 0)

    def test_continuation_native_forms_require_unanimous_winner(self):
        self.mask.form_peers.add(('乙', '己'))
        self.vocab['ㄅㄆ'] = {'甲己'}
        self.guard.count = lambda v: 4 if v == '甲己' else 0
        self.assertEqual(self.follow(native=self.alt), self.text)
        self.post[1]['乙'] = -2.
        self.assertEqual(self.follow(native=self.alt), self.alt)
        self.assertEqual(self.calls, 0)
        self.assertEqual(self.follow(), self.text)
        self.post[1]['庚'] = -1.
        self.assertEqual(self.follow(native=self.alt), self.text)
        self.post[1]['庚'] = -4.
        self.guard.usage['甲乙'] = 2
        self.assertEqual(self.follow(native=self.alt), self.text)

    def test_continuation_same_on_unstable_context(self):
        self.post[1]['己'] = -2.
        # 沒有前文時，原遮罩就是去掉前文的分數，不重算。
        self.assertEqual(self.follow(score=(0., 4.), empty=-.4), self.alt)
        self.assertEqual(self.follow(score=(0., 4.), empty=-.4, left='辛'), self.text)
        self.assertEqual(self.follow(score=(0., 4.), empty=2., left='辛'), self.alt)
        self.assertEqual(self.follow(score=(0., 4.), empty=2., left='辛', native=self.alt), self.text)

    def test_continuation_growing_word_and_semantic_support(self):
        self.vocab['ㄅㄆ'] = {'甲己'}
        self.post[1]['己'] = -2.5
        self.assertEqual(self.follow(score=(3., -.5)), self.alt)
        self.assertEqual(self.follow(score=(.5, .5)), self.text)
        self.vocab['ㄅㄆ'].add('甲乙')
        self.mask.meaning_peers.add(('乙', '己'))
        self.assertEqual(self.follow(score=(4., 1.)), self.alt)
        self.assertEqual(self.follow(score=(4., 1.), empty=-4.), self.text)

    def test_invalid_starting_scores_do_not_resolve_ambiguity(self):
        self.post[3] = {'丁': -.5, '辛': -1.}
        self.ev[1][1] = 3.
        self.ev[3] = np.array([0., 3.])
        for position in (1, 3):
            for row, key in ((self.ev[position], 1), (self.post[position], self.text[position])):
                previous = row[key]
                for invalid in (math.nan, math.inf, -math.inf):
                    row[key] = invalid
                    self.assertEqual(self.choose(), self.text)
                    self.assertEqual(self.follow(), self.text)
                row[key] = previous
        self.assertEqual(self.stats['extensions_invalid'], 12)

    def test_native_end_requires_a_real_successor(self):
        self.text = self.text[:2]
        self.phones = self.phones[:2]
        self.post = self.post[:2]
        self.nearby = {-1: 2.}
        self.vocab['ㄅㄆ'] = {'甲己'}
        self.assertEqual(self.follow(score=(3., -.5)), self.text)
        self.assertEqual(self.follow(score=(3., -.5), native='甲己'), '甲己')

    def test_native_internal_needs_either_form_of_right_support(self):
        self.nearby = {-1: 2., 1: -.2}
        self.vocab['ㄅㄆ'] = {'甲己'}
        self.assertEqual(self.follow(score=(3., -.5)), self.text)
        self.assertEqual(self.follow(score=(3., .5)), self.alt)

    def test_restore_needs_one_difference_and_independent_scores(self):
        self.nearby = {-1: .5, 1: -.4}
        self.assertEqual(self.follow(native=self.alt, score=(2., -1.), blank=1.1), self.alt)
        self.assertEqual(self.follow(native=self.alt, score=(2., -1.), blank=1.), self.text)
        self.assertEqual(self.follow(native=self.alt, score=(1., -1.), blank=2.), self.text)
        self.assertEqual(self.follow(native='甲己丙辛戊', score=(2., -1.), blank=2.), self.text)
        self.assertEqual(self.follow(native=self.alt, blank=math.nan), self.text)
        self.nearby = {-1: -.3, 1: -.4}
        self.assertEqual(self.follow(native=self.alt, left='甲', blank=2.), self.text)
        self.assertEqual(self.follow(native=self.alt, fixed={1}, blank=2.), self.text)

    def test_continuation_scores_have_identical_target_boundaries(self):
        from continuation import _conditional
        with patch('language.mlx_conditional_scores', return_value=[-2., -4., -5., -1., -6., -3.]) as score:
            self.assertEqual(_conditional(None, None, self.text, '前文', 1, '己', True), (1., -2., 2.))
            jobs = score.call_args.args[2]
            self.assertEqual([target for _, target in jobs], ['乙', '丙丁戊', '乙', '己', '丙丁戊', '己'])
            self.assertEqual(jobs[2][0], jobs[5][0])
            self.assertIn('前文甲□丙丁戊', jobs[2][0])
            self.assertTrue(score.call_args.kwargs['separate_tokens'])
            score.return_value = [-2., -4., -1., -6.]
            self.assertEqual(_conditional(None, None, self.text, '前文', 1, '己', False), (1., -2., 0.))
            self.assertEqual(len(score.call_args.args[2]), 4)

    def test_continuation_failure_retains_old_result_and_clears_cache(self):
        from worker import CommitRanker
        subject = CommitRanker.__new__(CommitRanker)
        subject.extensions = Mock(return_value=self.text)
        subject.native_evidence = self.guard
        subject.continuation = Mock(side_effect=RuntimeError('合成失敗'))
        subject.beam = SimpleNamespace(stats=Counter())
        subject.recent = {'舊': 1}
        subject.light = subject.light_tokenizer = None
        def invoke():
            return subject.apply_extensions(self.text, self.phones, '', self.text, self.post, set(), self.ev, self.menu)
        self.assertEqual(invoke(), self.text)
        self.assertIsNone(subject.continuation)
        self.assertFalse(subject.recent)
        self.assertEqual(subject.beam.stats['continuation_disabled'], 1)
        subject.extensions.return_value = self.alt
        self.assertEqual(invoke(), self.alt)


class InvalidNeighborsSmoke(unittest.TestCase):
    def test_invalid_comparison_cannot_resolve_a_tie(self):
        import extensions
        fixture = ExtensionsSmoke()
        fixture.setUp()
        fixture.post[3] = {'丁': -.5, '辛': -1.}
        fixture.ev[3] = np.array([0., 3.])
        guard = fixture.guard
        for invalid in (None, {1: float('nan')}, {2: float('inf')}):
            for pair in ([invalid, fixture.nearby], [fixture.nearby, invalid]):
                with patch.object(extensions, 'neighbors', side_effect=pair):
                    result = extensions.select(fixture.text, fixture.phones, '', fixture.text,
                                               fixture.post, set(), fixture.ev, fixture.menu,
                                               guard, fixture.stats)
                    self.assertEqual(result, fixture.text)
        self.assertEqual(fixture.stats['extensions_invalid'], 6)

    def test_score_overflow_is_distinct_from_no_neighbors(self):
        from extensions import neighbors
        import mlx.core as mx
        mask = SimpleNamespace(vocab={'甲': 0, '乙': 1, '丙': 2})
        mask.logits = Mock(return_value=mx.array([[1., 2., 3.], [2., float('nan'), 4.]]))
        self.assertIsNone(neighbors(mask, '甲乙', '', 0, '丙'))
        self.assertEqual(neighbors(mask, '甲', '', 0, '丙'), {})


class WorkerSmoke(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='UnifyIME-WorkerSmoke-')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def reading_case(self, text='甲行乙'):
        from reading_context import ReadingContext
        phone = 'ㄏㄤˊ'
        table = {'format': 1, 'total': {'行': 80, '杭': 30},
                 'primary': {'行': 'ㄒㄧㄥˊ', '杭': phone}, 'unusual': {'行': [phone]}}
        path = self.root / 'usage.json'
        path.write_text(json.dumps(table), encoding='utf-8')
        self.readings = {'行': {phone: .02, 'ㄏㄤˋ': .03, 'ㄒㄧㄥˊ': .95}}
        self.reader = Mock(labels={'行': {phone: 0, 'ㄏㄤˋ': 1, 'ㄒㄧㄥˊ': 2}}, single={'杭': phone})
        self.reader.probabilities.side_effect = lambda queries: {
            (line, pos): self.readings[line[pos]] for line, pos in queries}
        self.entries = {}
        singles = {'ㄐㄧㄚˇ': {'甲'}, phone: {'行', '杭'}, 'ㄧˇ': {'乙'}}
        lexicon = Mock(singles=singles, get=self.entries.get)
        self.mask = Mock(allowed={phone: {0: '行', 1: '杭'}}, variant={}, simplified=set())
        layer = ReadingContext(path, Mock(lexicon=lexicon), self.mask, self.reader)
        phones = [next(p for p, chars in singles.items() if c in chars) for c in text]
        self.posterior = [{'行': -.1, '杭': -2.4} if c == '行' else {c: 0.} for c in text]
        self.evidence = {i: np.array([0., -.5], dtype='f') for i, c in enumerate(text) if c == '行'}

        def apply(protected=()):
            return layer.select(text, phones, '前', self.posterior, set(protected), self.evidence)
        return apply

    def test_reading_invalid_distribution(self):
        apply = self.reading_case()
        for value in (0., float('nan'), -1., 2.):
            self.readings['行'] = {'ㄏㄤˊ': 0., 'ㄒㄧㄥˊ': value}
            self.assertEqual(apply(), '甲行乙')

    def test_reading_rejects_inconsistent_table(self):
        from reading_context import ReadingContext
        self.reading_case()
        path = self.root / 'usage.json'
        data = json.loads(path.read_text())
        data['primary']['行'] = data['unusual']['行'][0]
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            ReadingContext(path, Mock(), self.mask, self.reader)

    def test_reading_disables_after_model_failure(self):
        from collections import Counter
        from worker import CommitRanker
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.beam = Mock(stats=Counter())
        ranker.recent = {'stale': 1}
        ranker.reading_context = Mock()
        ranker.reading_context.select.side_effect = RuntimeError('測試用反查錯誤')
        self.assertEqual(ranker.apply_reading_context('保留', [], '', [], set(), {}), '保留')
        self.assertEqual(ranker.beam.stats['reading_context_disabled'], 1)
        self.assertIsNone(ranker.reading_context)
        self.assertFalse(ranker.recent)

    def test_reading_sums_old_tones_before_replacing(self):
        apply = self.reading_case()
        self.assertEqual(apply(), '甲杭乙')
        self.readings['行'] = {'ㄏㄤˊ': .02, 'ㄏㄤˋ': .07, 'ㄒㄧㄥˊ': .91}
        self.assertEqual(apply(), '甲行乙')

    def test_reading_requires_exact_new_tone(self):
        apply = self.reading_case()
        self.reader.single.clear()
        self.reader.labels['杭'] = {'ㄏㄤˊ': 0, 'ㄏㄤˋ': 1}
        self.readings['杭'] = {'ㄏㄤˊ': .89, 'ㄏㄤˋ': .11}
        self.assertEqual(apply(), '甲行乙')
        self.readings['杭'] = {'ㄏㄤˊ': .94, 'ㄏㄤˋ': .06}
        self.assertEqual(apply(), '甲杭乙')

    def test_reading_respects_fixed_positions_and_missing_scores(self):
        apply = self.reading_case()
        self.assertEqual(apply({1}), '甲行乙')
        self.evidence.clear()
        self.assertEqual(apply(), '甲行乙')

    def test_reading_keeps_all_overlapping_words(self):
        apply = self.reading_case()
        self.entries['ㄐㄧㄚˇㄏㄤˊ'] = {'甲行': 1, '甲杭': 1}
        self.entries['ㄏㄤˊㄧˇ'] = {'行乙': 1}
        self.assertEqual(apply(), '甲行乙')
        self.entries['ㄏㄤˊㄧˇ']['杭乙'] = 1
        self.assertEqual(apply(), '甲杭乙')

    def test_reading_blocks_variants_and_simplified_candidates(self):
        apply = self.reading_case()
        self.mask.variant['行'] = {'杭'}
        self.assertEqual(apply(), '甲行乙')
        self.mask.variant.clear()
        self.mask.simplified.add('杭')
        self.assertEqual(apply(), '甲行乙')

    def test_reading_needs_phonetic_and_context_support(self):
        apply = self.reading_case()
        self.posterior[1]['杭'] = -4.2
        self.assertEqual(apply(), '甲行乙')
        self.posterior[1]['杭'] = -2.4
        self.evidence[1][1] = -1.1
        self.assertEqual(apply(), '甲行乙')

    def test_reading_abstains_when_two_positions_qualify(self):
        apply = self.reading_case('甲行行乙')
        self.assertEqual(apply(), '甲行行乙')
        self.assertEqual(apply({1}), '甲行杭乙')

    def test_tokenizer_layout_and_offsets(self):
        symbols = list('台灣人ABC，。[]') + ['<unk>'] + [f'<0x{i:02X}>' for i in range(256)]
        merges = [('台', '灣'), ('台灣', '人'), ('A', 'B'), ('AB', 'C'),
                  ('A', 'A'), ('AA', 'A'), (']', '，'), (']，', '[')]
        symbols.extend(a + b for a, b in merges)
        vocab = {token: i for i, token in enumerate(symbols)}
        reference = Tokenizer(models.BPE(vocab, merges, unk_token='<unk>', byte_fallback=True))
        reference.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        reference.add_special_tokens(['<tag>'])
        data = json.loads(reference.to_str())
        texts = ['', '台灣人。', 'ABCAAAB', '  ABC\n台灣人\t<tag>台灣', '😀，A', ']，[台灣']
        expected = [reference.encode(text, add_special_tokens=False) for text in texts]
        path = self.root / 'tokenizer.json'
        # 縮小批次確保測到跨行、單行及不同空白下的分批解析。
        with patch.object(compact_bpe, '_CHUNK_SIZE', 8):
            for indent, separator in [(None, ','), (None, ' ,  '), (2, ','), ('\t', ' ,')]:
                with self.subTest(indent=indent, separator=separator):
                    path.write_text(json.dumps(data, indent=indent, separators=(separator, ' : '),
                                               ensure_ascii=False), encoding='utf-8')
                    tokenizer = compact_bpe.CompactBPE(path)
                    result = tokenizer(texts, return_offsets_mapping=True)
                    self.assertEqual(list(result['input_ids']), [item.ids for item in expected])
                    self.assertEqual(list(result['offset_mapping']), [item.offsets for item in expected])

    def test_tokenizer_with_array_after_merges(self):
        # 排序後的 JSON 會在合併表之後才寫入詞彙及前置分詞器的陣列。
        reference = Tokenizer(models.BPE({'台': 0, '灣': 1, '台灣': 2}, [('台', '灣')]))
        reference.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit()])
        path = self.root / 'tokenizer.json'
        path.write_text(json.dumps(json.loads(reference.to_str()), sort_keys=True), encoding='utf-8')
        expected = reference.encode('台灣 台', add_special_tokens=False)
        self.assertEqual(compact_bpe.CompactBPE(path).encode('台灣 台'), (expected.ids, expected.offsets))

    def test_lexicon_preserves_order_and_first_weight(self):
        (self.root / 'phrase_map.tsv').write_text('甲\t臺灣\t7\n乙\t餘\t3\n甲\t台灣\t4\n')
        (self.root / 'common_map.tsv').write_text('甲\t臺灣\t9\n乙\t魚\t4\n甲\tABC\t3\n')
        with patch('lattice.hash', return_value=3, create=True):
            lexicon = Lexicon(self.root)
            self.assertEqual(list(lexicon.get('甲').items()), [('臺灣', 7), ('台灣', 4)])
            self.assertEqual(lexicon.singles, {'乙': {'魚', '餘'}})
            self.assertIsNone(lexicon.get('丙'))

    def test_context_matches_direct_lookup(self):
        path = self.root / 'counts.bin'
        total = 1 << 48
        rows = [(1, 17), (2, 6), (0x10002, 8), (0x10002, 4), (0x100020003, 3),
                (0x1000200030004, 2), (0x20003, 3), (0xffff, 1 << 36), (0xffffffffffffffff, 11)]
        counts = dict(rows)
        path.write_bytes(b'UCHGRAM1' + struct.pack('<Q', total) + np.array(rows, dtype='<u8').tobytes())
        context = CharacterContext(path)
        for gram in [*counts, 0, 0x1000200030005, 0xffff0000]:
            self.assertEqual(context.count(gram), counts.get(gram, 0))
            value = (counts.get(gram & 0xffff, 0) + 0.1) / total
            for bits in (32, 48, 64):
                key = gram & ((1 << bits) - 1)
                if not key >> 16:
                    break
                count = counts.get(key >> 16, 0)
                if count:
                    prior = 8 + 1.8 * math.sqrt(count)
                    value = (counts.get(key, 0) + prior * value) / (count + prior)
            self.assertEqual(context.log_probability(gram), math.log(value))

    def test_posterior_scores_match_scalar_reference(self):
        left = [{'子': -0.3, '字': -4.5}, {'型': -3.0}]
        right = [{'子': -0.5, '紫': -6.7}, {'型': -0.01}]
        actual = combine_posteriors(left, right)
        for index, (a, b) in enumerate(zip(left, right)):
            expected = {key: float(np.logaddexp(a.get(key, -math.inf), b.get(key, -math.inf))) - math.log(2)
                        for key in sorted(a.keys() | b.keys())}
            self.assertEqual(list(actual[index].items()), list(expected.items()))
        self.assertEqual(combine_posteriors(None, right), right)

    def split_dictionary(self):
        (self.root / 'common_map.tsv').write_text(
            '甲\t一\n乙\t二\n乙\t貳\n丙\t三\n丙\t參\n丁\t四\n戊\t五\n己\t六\n')
        (self.root / 'phrase_map.tsv').write_text(
            '乙丙丁\t二三四\t4\n戊己\t五六\t5\n')
        return Lexicon(self.root)

    def test_only_repair_changed_slots_next_to_a_real_cut(self):
        from worker import preserve_split_words
        lex = self.split_dictionary()
        phones = list('甲乙丙丁')
        def repair(s, width):
            return preserve_split_words(s, '一二三四', phones, width, lex)
        self.assertEqual(repair('一貳參四', 2), '一二三四')
        self.assertEqual(repair('一貳三四', 2), '一二三四')
        self.assertEqual(repair('一貳參四', 4), '一貳參四')
        self.assertEqual(repair('一貳參四', 3), '一貳參四')
        self.assertEqual(repair('一貳參肆', 2), '一貳參肆')
        self.assertEqual(repair('一貳參', 2), '一貳參')
        lex.singles['乙'].remove('二')
        self.assertEqual(repair('一貳參四', 2), '一貳參四')

    def test_split_preserves_alternative_and_adjacent_words(self):
        from worker import preserve_split_words
        lex = self.split_dictionary()
        phones = list('甲乙丙丁')
        def repair():
            return preserve_split_words('一貳參四', '一二三四', phones, 2, lex)
        lex.get('乙丙丁')['二三四'] = 0
        self.assertEqual(repair(), '一貳參四')
        lex.get('乙丙丁')['二三四'] = 1
        for key, word in [('乙丙', '貳參'), ('甲乙', '一貳'), ('丙丁', '參四')]:
            with self.subTest(word=word):
                lex._lookup(key)[word] = 0
                self.assertEqual(repair(), '一貳參四')
                del lex._lookup(key)[word]

    def test_split_is_local_to_a_completed_clause(self):
        from worker import decode_clauses
        ranker = Mock()
        ranker.decoder.max_slots = 3
        ranker.lattice.lex = self.split_dictionary()
        phones = list('甲乙丙丁戊己')
        native = '一二三四五六'
        ranker.predict_chunk.side_effect = ['一二參', '四五六']
        self.assertEqual(decode_clauses(ranker, '', phones, native, [[0, 6]]), native)
        ranker.predict_chunk.side_effect = ['一二參', '四五六']
        self.assertEqual(decode_clauses(ranker, '', phones, native, [[0, 3], [3, 6]]), '一二參四五六')
        ranker.predict_chunk.side_effect = ['一二參', None]
        self.assertIsNone(decode_clauses(ranker, '', phones, native, [[0, 6]]))
        ranker.predict_chunk.side_effect = ['一二參', '四五六']
        self.assertEqual(decode_clauses(ranker, '', ['，'] + phones, '，' + native, [[1, 7]]), '，' + native)

    def test_reuse_only_complete_unchanged_chunks(self):
        from worker import CommitRanker, decode_clauses
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.recent = {}
        ranker.beam = Mock(stats=Counter())
        ranker.decoder = Mock(max_slots=32)
        ranker.decode = Mock(side_effect=lambda prefix, phones, posterior, native: native)
        phones = ['ㄧ', 'ㄦˋ', 'ㄙㄢ']
        with patch('worker.time.monotonic', return_value=1) as clock:
            def predict(left='', syllables=phones, original='一二三'):
                return ranker.predict_chunk(left, syllables, original)

            self.assertEqual(predict(), '一二三')
            self.assertEqual(decode_clauses(ranker, '', phones + ['，'] + phones, '一二三，一二三',
                                            [[0, 3], [4, 7]]), '一二三，一二三')
            self.assertEqual(ranker.decoder.score.call_count, 2)
            predict('左文')
            predict(syllables=['ㄧˊ', *phones[1:]])
            predict(original='壹貳參')
            self.assertEqual(ranker.decoder.score.call_count, 5)
            clock.return_value = 12
            predict()
            self.assertEqual(ranker.decoder.score.call_count, 6)
            for i in range(12):
                predict(str(i))
            self.assertEqual(len(ranker.recent), 8)
            ranker.decoder.score.return_value = None
            self.assertIsNone(predict('未完成'))
            ranker.decoder.score.return_value = [{}] * 3
            self.assertEqual(predict('未完成'), '一二三')
            for name in ('budget_exhausted', 'stronger_skipped', 'extensions_invalid', 'continuation_invalid',
                         'extensions_disabled', 'continuation_disabled'):
                def interrupted(*args):
                    ranker.beam.stats[name] += 1
                    return '壹貳參'
                ranker.decode.side_effect = interrupted
                self.assertEqual(predict(name), '壹貳參')
                ranker.decode.side_effect = None
                ranker.decode.return_value = '一二三'
                self.assertEqual(predict(name), '一二三')

    def test_shared_projection_matches_full_scores(self):
        try:
            import mlx.core as mx
        except ImportError as error:
            if 'No Metal device available' in str(error):
                self.skipTest('此環境無法初始化 Metal，請在本機模型環境重跑')
            raise
        from language import projection_rows
        with mx.stream(mx.cpu):
            for length in (3, 40):
                tokens = [list(range(length)) + [i] for i in range(4)]
                positions = [(i, j) for i, row in enumerate(tokens) for j in range(len(row))]
                rows, offsets, mapping = projection_rows(tokens, positions)
                self.assertEqual(len(rows), len(positions) if length == 3 else length + len(tokens))
                hidden = mx.array(tokens, dtype=mx.float32)
                all_rows, all_offsets = map(mx.array, zip(*positions))
                targets = mx.array([i % 5 for i in range(len(positions))])

                def scores(states, selection):
                    logits = states[:, None] * mx.arange(5, dtype=mx.float32)[None, :]
                    return logits[selection, targets] - mx.logsumexp(logits, axis=1)[selection]

                full = scores(hidden[all_rows, all_offsets], mx.arange(len(positions)))
                shared = scores(hidden[rows, offsets], mx.array(mapping))
                np.testing.assert_array_equal(np.array(shared), np.array(full))


class WordContextSmoke(unittest.TestCase):
    def setUp(self):
        from lattice import WordContext
        self.original = '甲乙丙丁'
        self.phones = ['a', 'b', 'c', 'd']
        self.entries = {'bc': {'乙己': 1}}
        self.values = {}
        lex = Mock(get=self.entries.get, singles={p: {c} for p, c in zip(self.phones, self.original)})
        context = Mock(total=100000, count=lambda key: self.values.get(key, 0))
        naer = {'unambiguous_variants': {}, 'frequencies': {'乙己': 1, '乙戊': 1}}
        self.model = WordContext(lex, context, naer, {})
        self.observe('乙己', 40)
        self.observe('甲乙己丁', 8)

    def observe(self, text, count):
        self.values[self.model.pack(text)] = count
        self.model.count.cache_clear()

    def choose(self):
        return self.model.select(self.original, self.phones)

    def test_context_requires_same_tones_and_consistent_evidence(self):
        self.assertEqual(self.choose(), '甲乙己丁')
        self.assertEqual(self.model.select(self.original, ['a', 'b', 'cˇ', 'd']), self.original)
        self.assertEqual(self.model.select('甲乙，丁', self.phones), '甲乙，丁')
        self.assertEqual(self.model.select(self.original, self.phones[:-1]), self.original)
        self.observe('乙丙丁', 1)
        self.assertEqual(self.choose(), self.original)

    def test_protect_common_characters_variants_and_words(self):
        self.observe('己', 100)
        self.assertEqual(self.choose(), self.original)
        self.observe('己', 0)
        self.model.variants['丙'] = {'己'}
        self.assertEqual(self.choose(), self.original)
        self.model.variants.clear()
        self.model.aliases['乙丙'] = '乙己'
        self.assertEqual(self.choose(), self.original)
        self.model.aliases.clear()
        self.entries['abc'] = {'甲乙丙': 1}
        self.assertEqual(self.choose(), self.original)

    def test_ambiguous_candidates_and_short_context(self):
        self.entries['bc']['乙戊'] = 1
        self.observe('乙戊', 30)
        self.observe('甲乙戊丁', 17)
        self.assertEqual(self.choose(), self.original)
        self.observe('甲乙戊丁', 0)
        self.observe('甲乙己丁', 0)
        self.observe('甲乙己', 8)
        self.assertEqual(self.choose(), '甲乙己丁')
        self.entries['bc']['乙丙'] = 2
        self.assertEqual(self.choose(), self.original)

    def test_native_skip_requires_clear_evidence_for_every_syllable(self):
        from worker import strong_native
        rows = [{'甲': 0.0}, {'乙': math.log(0.6), '丙': math.log(0.3), '丁': math.log(0.1)}]
        self.assertTrue(strong_native('甲乙', '甲乙', rows))
        self.assertFalse(strong_native('甲乙', '甲丙', rows))
        self.assertFalse(strong_native('甲丙', '甲丙', rows))
        rows[1] = {'乙': math.log(0.55), '丙': math.log(0.45)}
        self.assertFalse(strong_native('甲乙', '甲乙', rows))
        self.assertFalse(strong_native('甲', '甲', rows))

    def test_search_coverage_and_agreement(self):
        from worker import covered_with_majority, protected_slots, preserves_supported_words
        rows = [{'甲': 0}, {'乙': math.log(0.5), '丙': math.log(0.3), '丁': math.log(0.2)}]
        self.assertTrue(covered_with_majority(rows, ['甲乙']))
        self.assertFalse(covered_with_majority(rows, ['甲丙']))
        rows[1].update(乙=math.log(0.4), 丁=math.log(0.3))
        self.assertFalse(covered_with_majority(rows, ['甲乙']))
        self.assertFalse(covered_with_majority(rows, ['甲乙', '戊乙']))
        self.assertTrue(covered_with_majority(rows, ['甲乙', '甲丙']))
        phones = ['a', 'b']
        self.assertFalse(protected_slots('甲乙', phones, '甲乙', [None, rows]))
        slots = protected_slots('甲乙', phones, '甲丙', [rows, rows])
        self.assertEqual(slots, (0,))
        self.assertTrue(preserves_supported_words('甲丙', '甲乙', phones, slots, {}))
        self.assertFalse(preserves_supported_words('丙乙', '甲乙', phones, slots, {}))
        dictionary = Mock(get={'ab': {'丙乙': 1}}.get, singles={})
        self.assertTrue(preserves_supported_words('丙乙', '甲乙', phones, slots, dictionary))

    def test_syllable_boundaries_and_protected_characters(self):
        from lattice import compatible
        singles = {'ㄓ': {'之'}, 'ㄨㄞˋ': {'外'}, 'ㄓㄨ': {'豬'}, 'ㄞˋ': {'愛'}}
        self.assertTrue(compatible('之外', ['ㄓ', 'ㄨㄞˋ'], singles))
        self.assertFalse(compatible('之外', ['ㄓㄨ', 'ㄞˋ'], singles))
        self.assertFalse(compatible('豬愛', ['ㄓ', 'ㄨㄞˋ'], singles))
        self.assertTrue(compatible('甲乙', ['ㄐㄧㄚˇ', 'ㄧˇ'], {}))
        self.assertEqual(self.model.select(self.original, self.phones, {2}), self.original)
        self.assertEqual(self.model.select(self.original, self.phones, {1}), '甲乙己丁')


class MaskedContextSmoke(unittest.TestCase):
    def test_optional_model_loading_failure_keeps_original_ranker(self):
        from worker import CommitRanker
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.variants = Mock()
        ranker.beam = Mock(stats=Counter())
        with patch('masked.MaskedContext') as loader:
            loader.return_value.warm.side_effect = RuntimeError('測試初始化失敗')
            ranker.load_masked(Path('無效權重'), Path('異體表'), Mock())
            self.assertIsNone(ranker.masked)
            self.assertEqual(ranker.beam.stats['masked_disabled'], 1)
            loader.return_value.warm.side_effect = None
            ranker.load_masked(Path('有效權重'), Path('異體表'), Mock())
            self.assertIs(ranker.masked, loader.return_value)

    def test_masked_choice_respects_phonetics_and_variants(self):
        from masked import MaskedContext
        context = MaskedContext.__new__(MaskedContext)
        context.allowed = {'ㄐㄧㄚˇ': {0: '甲', 1: '假', 2: '賈'}}
        context.variant = {}
        context.simplified = set()
        scores = np.asarray([0, 4, 3, 7, 6, 5, 4.5, 4, 3, 2])
        choose = lambda: context.choose(scores, 0, 'ㄐㄧㄚˇ', '甲')
        self.assertEqual(choose(), '甲')
        scores[1] = 4.25
        self.assertEqual(choose(), '假')
        context.variant['甲'] = {'假'}
        self.assertEqual(choose(), '甲')
        context.variant.clear()
        context.simplified.add('假')
        self.assertEqual(choose(), '甲')
        context.simplified.clear()
        scores[2:] = 9
        self.assertEqual(choose(), '賈')
        del context.allowed['ㄐㄧㄚˇ'][2]
        self.assertEqual(choose(), '甲')

    def test_masked_homophone_outside_top8(self):
        from masked import MaskedContext
        ctx = MaskedContext.__new__(MaskedContext)
        ctx.allowed = {'ㄐㄧㄚˇ': {0: '甲', 1: '假', 2: '賈'}}
        ctx.variant, ctx.simplified = {}, set()
        scores = np.asarray([0., 5., 1.] + [6.] * 10, dtype=np.float32)
        def choose():
            return ctx.homophone(scores, 0, 'ㄐㄧㄚˇ', '甲')
        self.assertEqual(ctx.choose(scores, 0, 'ㄐㄧㄚˇ', '甲'), '甲')
        self.assertEqual(choose(), '假')
        ctx.variant['甲'] = {'假'}
        self.assertEqual(choose(), '甲')
        ctx.variant.clear()
        ctx.simplified.add('假')
        self.assertEqual(choose(), '甲')
        ctx.simplified.clear()
        scores[1] = 4
        self.assertEqual(choose(), '甲')
        scores[1], scores[2] = 5, 4.75
        self.assertEqual(choose(), '甲')
        scores[2], scores[3] = 1, 18
        self.assertEqual(choose(), '甲')

    def test_native_agreement_is_local_to_the_same_reading(self):
        from masked import MaskedContext
        import mlx.core as mx
        ctx = MaskedContext.__new__(MaskedContext)
        ctx.vocab = {'甲': 0, '假': 1, '賈': 2}
        ctx.allowed = {'a': {0: '甲', 1: '假', 2: '賈'}}
        ctx.variant, ctx.simplified = {}, set()
        lex = Mock(get={}.get, singles={})
        scores = [0., 3., -1.] + [-1.] * 8
        ctx.logits = lambda ids, pos: mx.array([scores] * len(pos))
        def choose():
            return ctx.select('', ['a'] * 3, '甲甲甲', {2}, native='假賈假', dictionary=lex)
        self.assertEqual(choose(), '假甲甲')
        scores[1] = 2
        self.assertEqual(choose(), '甲甲甲')
        scores[1], scores[2] = 3, 2.8
        self.assertEqual(choose(), '甲甲甲')
        scores[2] = -1
        ctx.variant['甲'] = {'假'}
        self.assertEqual(choose(), '甲甲甲')

    def test_masked_homophone_keeps_first_proposal_if_extension_breaks_word(self):
        from masked import MaskedContext
        import mlx.core as mx
        ctx = MaskedContext.__new__(MaskedContext)
        ctx.vocab = {'甲': 0, '假': 1, '乙': 2, '丙': 3, '丁': 4}
        ctx.allowed = {'a': {0: '甲', 1: '假'}, 'c': {3: '丙', 4: '丁'}}
        ctx.variant, ctx.simplified = {}, set()
        ctx.logits = lambda ids, pos: mx.array([[0., 5., 0., 0., 0.] + [6.] * 10,
                                               [0., 0., 0., 0., 8.] + [0.] * 10])
        entries = {'ab': {'甲乙': 1}}
        lex = Mock(get=entries.get, singles={})
        def submit():
            return ctx.select('', ['a','b','c'], '甲乙丙', set(), native='甲乙丙', dictionary=lex)
        self.assertEqual(submit(), '甲乙丁')
        entries['ab']['假乙'] = 1
        self.assertEqual(submit(), '假乙丁')

    def test_mask_only_disagreement_or_unseen_pairs_with_context(self):
        from masked import MaskedContext
        text = '甲乙丙丁戊己庚辛'
        pick = MaskedContext.review_positions
        self.assertEqual(pick(text, text, lambda _: 1), set())
        self.assertEqual(pick(text, text[:-1], lambda _: 0), set())
        self.assertEqual(pick(text, '甲乙丙甲戊己庚辛', lambda _: 1), set(range(1, 6)))
        self.assertEqual(pick(text, text, lambda pair: pair != '丙丁'), set(range(6)))
        self.assertEqual(pick(text, text, lambda pair: pair != '庚辛'), set(range(4, 8)))

    def test_agreed_phrase_requires_a_legal_replacement_with_matching_boundaries(self):
        from masked import MaskedContext
        valid = MaskedContext.respects_phrases
        phones = ['a', 'b', 'c', 'd']
        entries = {'bc': {'乙丙': 1}}
        lex = Mock(get=entries.get, singles={})
        self.assertFalse(valid('甲乙丙丁', '戊乙丙丁', '甲己丙丁', phones, lex))
        self.assertTrue(valid('甲乙丙丁', '戊乙丙丁', '辛乙丙丁', phones, lex))
        self.assertTrue(valid('甲乙丙丁', '甲己丙丁', '甲己丙丁', phones, lex))
        entries['bc']['己丙'] = 3
        self.assertTrue(valid('甲乙丙丁', '戊乙丙丁', '甲己丙丁', phones, lex))
        self.assertFalse(valid('甲乙丙丁', '戊乙丙丁', '甲己丙丁', phones[:-1], lex))

    def test_masked_positions_and_batching(self):
        from masked import MaskedContext
        import mlx.core as mx
        context = MaskedContext.__new__(MaskedContext)
        context.vocab = {'甲': 0, '假': 1, '乙': 2}
        context.allowed = {'ㄐㄧㄚˇ': {0: '甲', 1: '假'}}
        context.variant, context.simplified = {}, set()
        batches = []

        def fake_logits(ids, positions):
            actual = np.asarray(ids)
            batches.append(len(actual))
            self.assertTrue(np.all((actual == 103).sum(axis=1) == 1))
            self.assertTrue(np.all(actual[np.arange(len(actual)), np.asarray(positions)] == 103))
            return mx.array([[0., 8., 1., 1., 1., 1., 1., 1.]] * len(actual))

        context.logits = fake_logits
        phones = ['ㄐㄧㄚˇ'] * 19
        self.assertEqual(context.select('甲', phones, '甲' * 18 + '乙', {3}), '假' * 3 + '甲' + '假' * 14 + '乙')
        self.assertEqual(batches, [16, 1])
        self.assertEqual(context.select('', phones, '甲' * 19, set(range(19))), '甲' * 19)
        self.assertEqual(batches, [16, 1])


class FixedPhraseSmoke(unittest.TestCase):
    def test_exact_missing_slot_needs_unambiguous_original_phrase(self):
        from phonetics import fixed_phrases
        phones = ['ㄧ', 'ㄦˋ', 'ㄙㄢ', 'ㄙˋ']
        spelling = {phone: [1] for phone in phones if phone != 'ㄦˋ'}
        dictionary = {'ㄧㄦˋ': {'一二': 1}, 'ㄧㄦˋㄙㄢ': {'一二三': 1}}
        self.assertEqual(fixed_phrases(phones, '一二三四', spelling, dictionary), {0: '一', 1: '二'})
        self.assertIsNone(fixed_phrases(phones, '一二三', spelling, dictionary))
        self.assertIsNone(fixed_phrases(phones, '壹貳參肆', spelling, dictionary))
        self.assertIsNone(fixed_phrases(phones, '一二三四', spelling, {'ㄧㄦˇ': {'一二': 1}}))
        self.assertIsNone(fixed_phrases(phones, '一二三四', spelling, {'ㄦˋ': {'二': 1}}))
        dictionary['ㄦˋㄙㄢ'] = {'二三': 1}
        self.assertIsNone(fixed_phrases(phones, '一二三四', spelling, dictionary))

    def test_multiple_unavailable_slots_require_non_overlapping_spans(self):
        from phonetics import fixed_phrases
        phones = list('甲乙丙丁戊')
        spelling = {'乙': [1], '丁': [1], '戊': [1]}
        words = {'甲乙': {'一二': 1}, '丙丁': {'三四': 1}}
        self.assertEqual(fixed_phrases(phones, '一二三四五', spelling, words), dict(enumerate('一二三四')))
        words = {'甲乙': {'一二': 1}, '乙丙': {'二三': 1}}
        self.assertIsNone(fixed_phrases(phones, '一二三四五', spelling, words))
        self.assertIsNone(fixed_phrases(phones, '一二三四五', spelling, {'甲乙': {'一二': 1}}))

    def test_only_recover_when_both_models_fail_and_never_keep_old_locks(self):
        from phonetics import ConsensusPronunciation
        model = ConsensusPronunciation.__new__(ConsensusPronunciation)
        model.dictionary = {'甲乙': {'一二': 1}}
        phones = list('甲乙丙')
        model.pumpkin = Mock(spell={'甲': [1], '丙': [2]})
        scored = [{'一': 0.}, {'二': 0.}, {'三': 0.}]
        model.pumpkin.score.side_effect = [None, scored, None]
        model.sloth = Mock()
        model.executor = Mock()
        model.executor.submit.return_value.result.side_effect = [[None], [scored]]
        self.assertEqual(model.score('前文', phones, '一二三'), scored)
        model.pumpkin.score.assert_called_with('前文', phones, {0: '一', 1: '二'})
        self.assertTrue(model.permits('一二參'))
        self.assertFalse(model.permits('壹二參'))
        self.assertFalse(model.permits('一'))
        self.assertFalse(model.permits(None))
        self.assertEqual(model.score('前文', phones, '一二三'), scored)
        self.assertIsNone(model.fixed)
        self.assertTrue(model.permits('壹二參'))
        self.assertEqual(model.pumpkin.score.call_count, 3)

    def test_fixed_characters_use_singleton_posteriors_without_mutating_spelling(self):
        from phonetics import Pumpkin
        model = Pumpkin.__new__(Pumpkin)
        model.units = Mock(return_value=[3, 5, 7])
        model.spell = {'甲': [1], '丙': [1, 2]}
        model.characters = ['一', '二', '三']
        model.chars = {c: i for i, c in enumerate(model.characters)}
        model.encode_context = Mock(return_value={})
        model.graph = Mock()
        model.graph.run.return_value = [np.zeros((1, 3, 3))]
        phones = list('甲乙丙')
        self.assertIsNone(model.score('', phones))
        self.assertIsNone(model.score('', phones, {0: '一', 1: '貳'}))
        scores = model.score('上下文', phones, {0: '一', 1: '二'})
        self.assertEqual(scores[:2], [{'一': 0.}, {'二': 0.}])
        self.assertEqual(set(scores[2]), {'二', '三'})
        model.encode_context.assert_called_once_with('上下文')
        self.assertEqual(model.spell, {'甲': [1], '丙': [1, 2]})
        self.assertIsNone(model.score('', phones))


class HomophoneRankerSmoke(unittest.TestCase):
    def setUp(self):
        from homophone import HomophoneRanker, FEATURES
        self.model = HomophoneRanker.__new__(HomophoneRanker)
        self.model.count = lambda _: 0
        self.words = {}
        self.model.lexicon = Mock(get=self.words.get)
        self.model.variant = {}
        self.model.simplified = set()
        self.model.allowed = {'a': {0: '甲', 1: '假'}}
        self.model.mean = np.zeros(FEATURES)
        self.model.scale = np.ones(FEATURES)
        self.model.weight = np.zeros((FEATURES, 16))
        self.model.bias = np.zeros(16)
        self.model.output = np.ones(16)
        self.phones = ['a', 'b', 'c']
        self.rows = [{'甲': math.log(.3), '假': math.log(.7)}, {}, {}]

    def proposal(self, evidence):
        return self.model.select('甲乙丙', self.phones, '', self.rows, (None, self.rows), evidence)

    def test_fixed_slot_and_low_confidence(self):
        self.assertEqual(self.proposal({}), '甲乙丙')
        self.assertEqual(self.proposal({0: None}), '甲乙丙')
        self.assertEqual(self.proposal({0: np.array([0., 9.])}), '甲乙丙')

    def test_support_and_boundaries(self):
        self.model.winner = lambda _: 0
        weak = {0: np.array([.5, 1.])}
        strong = {0: np.array([0., 5.])}
        self.assertEqual(self.proposal(weak), '甲乙丙')
        self.assertEqual(self.proposal(strong), '假乙丙')
        self.words['ab'] = {'甲乙': 0}
        self.assertEqual(self.proposal(strong), '甲乙丙')
        self.words['ab']['假乙'] = 0
        self.assertEqual(self.proposal(weak), '假乙丙')
        self.model.variant['甲'] = {'假'}
        self.assertEqual(self.proposal(strong), '甲乙丙')
        self.model.variant.clear()
        self.model.simplified.add('假')
        self.assertEqual(self.proposal(strong), '甲乙丙')

    def test_bad_weights_and_fallback(self):
        from homophone import HomophoneRanker
        from worker import CommitRanker
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rank.npz'
            np.savez(path, mean=np.ones(2))
            with self.assertRaises(ValueError):
                HomophoneRanker(path, self.model, self.model)
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.recent = {'舊結果': (0, '原字')}
        ranker.phrase_context = Mock()
        ranker.reranker = Mock()
        ranker.reranker.select.side_effect = ValueError('權重損壞')
        ranker.beam = Mock(stats=Counter())
        ranker.decoder = Mock()
        self.assertEqual(ranker.apply_reranker('甲乙丙', self.phones, '', self.rows, {}), '甲乙丙')
        self.assertIsNone(ranker.reranker)
        self.assertIsNone(ranker.phrase_context)
        self.assertFalse(ranker.recent)
        self.assertEqual(ranker.beam.stats['reranker_disabled'], 1)

    def test_extra_position_does_not_change_original_mask(self):
        import mlx.core as mx
        from masked import MaskedContext
        mask = MaskedContext.__new__(MaskedContext)
        mask.vocab = {'甲': 0, '假': 1}
        mask.allowed = self.model.allowed
        mask.logits = Mock(return_value=mx.array([[0., 9.] + [0.] * 8]))
        evidence = {0: None}
        result = mask.select('', self.phones, '甲乙丙', {0}, evidence=evidence)
        self.assertEqual(result, '甲乙丙')
        self.assertEqual(evidence[0][1], 9.)
        mask.logits.assert_called_once()


class TitleContextSmoke(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / 'titles.bin'
        self.words = {}
        self.counts = {}
        self.phones = ['aˇ', 'b', 'c', 'd']
        readings = {'aˇ': '甲假賈', 'aˋ': '甲', 'b': '乙', 'c': '丙', 'd': '丁'}
        self.source = Mock(lexicon=Mock(singles=readings, get=self.words.get),
                           context=Mock(total=1000000), aliases={})
        self.source.count = lambda word: self.counts.get(word, 0)
        self.mask = Mock(variant={}, simplified=set())
        self.posterior = [{'甲': math.log(.7)}, {}, {}, {}]

    def make_index(self, *names):
        from title_context import TitleContext, BUCKETS, HEADER
        import zlib
        bucket = zlib.crc32(b'a b c') & (BUCKETS - 1)
        payload = b''.join(bytes([len(w)]) + w.encode('utf-16-le') for w in names)
        offsets = bytes((bucket+1)*4) + struct.pack('<I', len(payload)) * (BUCKETS-bucket)
        self.file.write_bytes(HEADER.pack(b'UTITLE01', BUCKETS, len(names)) + offsets + payload)
        ctx = TitleContext(self.file, self.source, self.mask)
        self.addCleanup(ctx.close)
        return ctx

    def test_phonetic_collision_and_tone(self):
        ctx = self.make_index('假乙丙', '戊乙丙', '甲乙丙戊')
        self.assertEqual(ctx.select('甲乙丙丁', self.phones, self.posterior, set()), '假乙丙丁')
        self.assertEqual(ctx.select('甲乙丙丁', ['aˋ','b','c','d'], self.posterior, set()), '甲乙丙丁')
        self.assertEqual(ctx.select('甲乙丙丁', self.phones, self.posterior, {0}), '甲乙丙丁')
        self.assertEqual(ctx.select('甲乙丙丁', self.phones[:-1], self.posterior, set()), '甲乙丙丁')

    def test_tied_names_and_longer_matches(self):
        ctx = self.make_index('假乙丙', '賈乙丙')
        self.assertEqual(ctx.select('甲乙丙丁', self.phones, self.posterior, set()), '甲乙丙丁')
        ctx.close()
        ctx = self.make_index('假乙丙', '甲乙丙丁')
        self.assertEqual(ctx.select('甲乙丙丁', self.phones, self.posterior, set()), '甲乙丙丁')

    def test_context_and_word_protection(self):
        ctx = self.make_index('假乙丙')
        def decode():
            return ctx.select('甲乙丙丁', self.phones, self.posterior, set())
        self.assertEqual(decode(), '假乙丙丁')
        self.words['aˇbc'] = {'甲乙丙': 0}
        self.assertEqual(decode(), '甲乙丙丁')
        self.words.clear()
        self.counts['甲乙丙'] = 4
        self.assertEqual(decode(), '甲乙丙丁')
        self.counts.clear()
        self.mask.simplified.add('假')
        self.assertEqual(decode(), '甲乙丙丁')
        self.mask.simplified.clear()
        self.mask.variant['甲'] = {'假'}
        self.assertEqual(decode(), '甲乙丙丁')
        self.mask.variant.clear()
        self.posterior[0]['甲'] = math.log(.99)
        self.assertEqual(decode(), '甲乙丙丁')

    def test_damaged_index_keeps_output(self):
        from title_context import TitleContext
        from worker import CommitRanker
        self.file.write_bytes(b'UTITLE01')
        with self.assertRaises(ValueError):
            TitleContext(self.file, self.source, self.mask)
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.recent = {'舊結果': (0, '原字')}
        ranker.titles = Mock()
        ranker.titles.select.side_effect = ValueError('標題索引長度不符')
        ranker.beam = Mock(stats=Counter())
        self.assertEqual(ranker.apply_titles('甲乙丙丁', self.phones, self.posterior, set()), '甲乙丙丁')
        self.assertIsNone(ranker.titles)
        self.assertFalse(ranker.recent)
        self.assertEqual(ranker.beam.stats['titles_disabled'], 1)


class PhraseContextSmoke(unittest.TestCase):
    def setUp(self):
        from phrase_context import PhraseContext

        class Words(dict):
            singles = {'aˇ': set('甲假賈嘉佳'), 'b': set('乙已'), 'c': set('丙')}

        self.lex = Words({'aˇb': {'甲乙': 3, '假乙': 2}})
        self.mask = Mock(vocab={c: i for i, c in enumerate('甲假賈嘉佳乙已丙', 10)}, simplified=set(), variant={})
        self.ctx = PhraseContext(self.lex, self.mask, Mock())
        self.left = '前文'
        self.text = '甲乙丙'
        self.phones = ['aˇ', 'b', 'c']
        self.post = [{'甲': -.8, '假': -.9}, {'乙': -.1, '已': -2.4}, {'丙': 0.}]
        self.protected = set()

    def candidates(self):
        return self.ctx.candidates(self.text, self.phones, self.post, self.protected)

    def select(self):
        return self.ctx.select(self.text, self.phones, self.left, self.post, self.protected)

    def test_tones_variant_and_lock_preserved(self):
        self.assertEqual([row[1] for row in self.candidates()], ['假乙丙'])
        self.protected.add(0)
        self.assertEqual(self.select(), self.text)
        self.protected.clear()
        self.mask.simplified.add('假')
        self.assertFalse(self.candidates())
        self.mask.simplified.clear()
        self.mask.variant['甲'] = {'假'}
        self.assertFalse(self.candidates())
        self.mask.variant.clear()
        self.phones[0] = 'aˊ'
        self.lex['aˊb'] = {'假乙': 4}
        self.assertFalse(self.candidates())
        self.mask.logits.assert_not_called()

    def test_overlapping_words_and_joint_changes(self):
        self.lex['aˇb'] = {'甲乙': 5, '假已': 5}
        self.assertEqual(self.candidates()[0][2], (0, 1))
        self.lex['bc'] = {'乙丙': 1}
        self.assertFalse(self.candidates())
        self.lex['bc']['已丙'] = 1
        self.assertEqual(self.candidates()[0][1], '假已丙')
        self.protected.add(1)
        self.assertFalse(self.candidates())

    def test_shared_proposals_and_phonetic_margin(self):
        self.lex['aˇbc'] = {'假乙丙': 5}
        self.assertEqual(len(self.candidates()), 1)
        self.assertEqual(self.candidates()[0][-2:], (0, 3))
        self.post[0]['假'] = -4.
        self.assertFalse(self.candidates())
        del self.post[0]['假']
        self.assertFalse(self.candidates())

    def test_limit_ignores_ties_and_requires_decisive_choice(self):
        for c in '賈嘉佳':
            self.lex['aˇb'][c + '乙'] = 1
            self.post[0][c] = -.9
        self.assertFalse(self.candidates())
        self.post[0].update({'賈': -.7, '嘉': -.6})
        self.assertEqual(len(self.candidates()), 2)
        self.ctx.scores = Mock(return_value=[(2., 3.), (2., 3.)])
        self.ctx.boundary.with_boundary.return_value = np.array([0., 2., 2.]), np.zeros(3)
        self.assertEqual(self.select(), self.text)

    def test_shared_mask_normalization_and_neighbors(self):
        import mlx.core as mx
        requests = []
        def produce(ids, pos):
            rows = np.array(ids)
            places = np.array(pos)
            self.assertTrue(np.all(rows[np.arange(len(rows)), places] == 103))
            self.assertEqual(rows.shape[1], len(self.text) + len(self.left) + 2)
            requests.extend(zip(map(tuple, rows), places))
            values = np.zeros((len(places), 110), dtype='f')
            values[:, self.mask.vocab['假']] = 2.
            for n, (seq, j) in enumerate(zip(rows, places)):
                if j > 3 and seq[3] == self.mask.vocab['假']:
                    values[n, 0] = 7.
            return mx.array(values)
        self.mask.logits.side_effect = produce
        scores, = self.ctx.scores(self.text, self.left, self.candidates())
        self.assertAlmostEqual(scores[0], 2., places=5)
        self.assertLess(scores[1], -2.)
        self.assertEqual(len(requests), 5)
        self.assertEqual(len(set(requests)), 5)
        self.assertEqual(self.select(), self.text)
        self.ctx.boundary.with_boundary.assert_not_called()

    def test_unchanged_context_and_sentence_must_both_improve(self):
        for direct, edge in ((0., 3.), (1., 2.), (float('nan'), 3.), (1., float('inf'))):
            self.ctx.scores = Mock(return_value=[(direct, edge)])
            self.assertEqual(self.select(), self.text)
        self.ctx.boundary.with_boundary.assert_not_called()
        self.ctx.scores = Mock(return_value=[(1., 3.)])
        self.ctx.boundary.with_boundary.return_value = np.array([0., 1.]), np.array([0., -5.])
        self.assertEqual(self.select(), self.text)
        self.ctx.boundary.with_boundary.return_value = np.array([0., 1.]), np.array([0., -1.])
        self.assertEqual(self.select(), '假乙丙')
        self.ctx.boundary.with_boundary.assert_called_with(self.left, [self.text, '假乙丙'])

    def test_invalid_posteriors_never_become_support(self):
        for key in ('甲', '假'):
            for val in (float('inf'), -float('inf'), float('nan'), None):
                self.post[0] = {'甲': -8., '假': -.9}
                if val is None:
                    del self.post[0][key]
                else:
                    self.post[0][key] = val
                self.assertFalse(self.candidates())

    def test_cached_score_can_rule_out_single_but_not_joint_edit(self):
        old, new = self.mask.vocab['甲'], self.mask.vocab['假']
        row = np.zeros(110)
        row[old] = 3.
        options = self.candidates()
        self.assertFalse(self.ctx.can_improve(self.text, options[0], {0: row}))
        self.assertTrue(self.ctx.can_improve(self.text, options[0], {0: None}))
        self.assertEqual(self.ctx.select(self.text, self.phones, '', self.post, set(), {0: row}), self.text)
        self.mask.logits.assert_not_called()
        row[new] = 4.
        self.assertTrue(self.ctx.can_improve(self.text, options[0], {0: row}))
        self.lex['aˇb'] = {'假已': 1}
        row[new] = 0.
        self.assertTrue(self.ctx.can_improve(self.text, self.candidates()[0], {0: row}))

    def test_mask_failure_releases_dependents_and_previous_choices(self):
        from worker import CommitRanker
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.masked = Mock()
        ranker.reading_context = Mock()
        ranker.native_evidence = Mock()
        ranker.boundary_checks = True
        ranker.masked.review_positions.return_value = [0]
        ranker.masked.select.side_effect = RuntimeError('遮罩失敗')
        ranker.word_context = Mock()
        ranker.lattice = Mock()
        ranker.beam = Mock(stats=Counter())
        ranker.phrase_context = self.ctx
        ranker.reranker = Mock()
        ranker.titles = titles = Mock()
        ranker.recent = {'舊結果': (0, '原字')}
        result = ranker.apply_mask('', self.phones, self.text, self.text, set(), {})
        self.assertEqual(result, self.text)
        self.assertFalse(ranker.recent)
        self.assertIsNone(ranker.masked)
        self.assertIsNone(ranker.reading_context)
        self.assertIsNone(ranker.native_evidence)
        self.assertFalse(ranker.boundary_checks)
        self.assertIsNone(ranker.reranker)
        self.assertIsNone(ranker.phrase_context)
        self.assertIsNone(ranker.titles)
        titles.close.assert_called_once()

    def test_error_keeps_current_text(self):
        from worker import CommitRanker
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.phrase_context = Mock()
        ranker.recent = {'舊結果': (0, '原字')}
        ranker.phrase_context.select.side_effect = RuntimeError('無法讀取模型分數')
        ranker.beam = Mock(stats=Counter())
        result = ranker.apply_phrases(self.text, self.phones, self.left, self.post, self.protected, {})
        self.assertEqual(result, self.text)
        self.assertIsNone(ranker.phrase_context)
        self.assertEqual(ranker.beam.stats['phrase_context_disabled'], 1)
        self.assertFalse(ranker.recent)


class TechnicalContextSmoke(unittest.TestCase):
    def setUp(self):
        from technical_context import TechnicalContext
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.text = '甲乙丙'
        self.phones = ['甲音', '乙音', '丙音']
        self.score = [{'甲': -.1}, {'乙': -1., '丁': -1.2}, {'丙': -.1}]
        self.evidence = {1: np.array([-.3, -.8], dtype=np.float32)}
        self.words = Mock()
        self.words.lexicon = Mock()
        self.words.lexicon.singles = {'乙音': {'乙', '丁'}}
        self.words.lexicon.get.return_value = {}
        self.words.count.return_value = 1
        self.mask = Mock(allowed={'乙音': {0: '乙', 1: '丁'}}, variant={}, simplified=set())
        self.weights = {k: np.zeros(v, dtype='f') for k, v in TechnicalContext.SHAPES.items()}
        self.weights['scale'][:] = 1.
        self.weights['constant'][:] = 2.
        np.savez(self.folder / 'rank.npz', **self.weights)
        token = int.from_bytes('甲丁'.encode('utf-16-be'), 'big')
        (self.folder / 'usage.dat').write_bytes(struct.pack('<8sQH', b'UTECH001', token, 8))
        (self.folder / 'sector.bin').write_bytes(struct.pack('<8sIfIf', b'USECTOR1', 1, 0., ord('甲'), 6.))
        self.ctx = TechnicalContext(self.folder, self.words, self.mask)

    def apply(self, fixed=()):
        return self.ctx.select(self.text, self.phones, '', self.text, self.score, fixed, self.evidence)

    def test_choice_and_protection(self):
        self.assertEqual(self.apply(), '甲丁丙')
        self.assertEqual(self.apply({1}), self.text)
        self.mask.simplified.add('丁')
        self.assertEqual(self.apply(), self.text)
        self.mask.simplified.clear()
        self.mask.variant['乙'] = {'丁'}
        self.assertEqual(self.apply(), self.text)

    def test_tone_and_word_boundaries(self):
        self.words.lexicon.singles['乙音'].remove('丁')
        self.assertEqual(self.apply(), self.text)
        self.words.lexicon.singles['乙音'].add('丁')
        for active in [{'甲乙'}, {'乙丙'}, {'甲乙丙'}, {'甲乙', '甲丁', '乙丙'}]:
            self.words.lexicon.get.return_value = active
            self.assertEqual(self.apply(), self.text)

    def test_no_candidate_without_reliable_scores(self):
        self.evidence[1] = None
        self.assertEqual(self.apply(), self.text)
        for value in (np.nan, np.inf, -np.inf):
            self.evidence[1] = [0., value]
            self.assertEqual(self.apply(), self.text)
            self.evidence[1] = [0., -1.]
            self.score[1]['丁'] = value
            self.assertEqual(self.apply(), self.text)
            self.score[1]['丁'] = -1.2

    def test_topic_skip_and_unknown(self):
        self.assertEqual(self.ctx.topic.score('甲乙丙', 0), .5)
        self.assertEqual(self.ctx.topic.score('甲丁丙', 1), self.ctx.topic.score('甲乙丙', 1))
        self.ctx.topic.score = Mock(return_value=.79)
        result = self.ctx.select(self.text, self.phones, '甲' + '乙' * 24, self.text, self.score, (), self.evidence)
        self.ctx.topic.score.assert_called_once_with('乙' * 24 + self.text, 25)
        self.assertEqual(result, self.text)

    def test_equal_confidence_is_ambiguous(self):
        self.ctx.candidates = Mock(return_value=[('甲丁丙', [0.] * 98), ('甲戊丙', [0.] * 98)])
        self.assertEqual(self.apply(), self.text)

    def test_reject_corrupt_assets(self):
        from technical_context import TechnicalContext, Usage, Topic
        path = self.folder / 'test.bin'
        for loader in (Topic, Usage):
            for data in (b'', bytes(64), bytes(16)):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    loader(path)
        path.write_bytes(struct.pack('<8sQQHH', b'UTECH001', 2, 1, 8, 8))
        with self.assertRaises(ValueError):
            Usage(path)
        self.weights['bias'][0] = np.nan
        np.savez(self.folder / 'rank.npz', **self.weights)
        with self.assertRaises(ValueError):
            TechnicalContext(self.folder, self.words, self.mask)

    def test_technical_rejects_malformed_member(self):
        from technical_context import TechnicalContext
        from zipfile import ZipFile, ZIP_DEFLATED
        path = self.folder / 'rank.npz'
        with ZipFile(path) as original:
            data = {k: original.read(k) for k in original.namelist()}
        for invalid in (bytes(len(data['bias.npy'])), b'x' * 2048):
            with ZipFile(path, 'w') as z:
                for k, raw in data.items():
                    z.writestr(k, invalid if k == 'bias.npy' else raw)
            with self.assertRaises(ValueError):
                TechnicalContext.load_weights(path)
        with ZipFile(path, 'w', compression=ZIP_DEFLATED) as z:
            for k, raw in data.items():
                z.writestr(k, raw)
        with self.assertRaises(ValueError):
            TechnicalContext.load_weights(path)

    def test_technical_shape_and_scale(self):
        from technical_context import TechnicalContext
        path = self.folder / 'rank.npz'
        self.weights['scale'][0] = 0.
        np.savez(path, **self.weights)
        with self.assertRaises(ValueError):
            TechnicalContext.load_weights(path)
        self.weights['scale'][0] = 1.
        self.weights['weight'] = self.weights['weight'].T
        np.savez(path, **self.weights)
        with self.assertRaises(ValueError):
            TechnicalContext.load_weights(path)

    def test_fallback_clears_results(self):
        from worker import CommitRanker
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.beam = Mock(stats=Counter())
        ranker.recent = {'cached': True}
        ranker.decoder = Mock(sources=())
        ranker.technical = Mock()
        ranker.technical.select.side_effect = ValueError('無效的模型輸入')
        result = ranker.apply_technical(self.text, self.phones, '', self.text, self.score, set(), self.evidence)
        self.assertEqual(result, self.text)
        self.assertIsNone(ranker.technical)
        self.assertFalse(ranker.recent)
        self.assertEqual(ranker.beam.stats['technical_disabled'], 1)


class OverlapSmoke(unittest.TestCase):
    def setUp(self):
        self.text = '甲乙丙丁'
        self.phones = ('ㄅ', 'ㄆ', 'ㄇ', 'ㄈ')
        self.vocab = {'ㄅㄆ': {'甲乙'}, 'ㄆㄇㄈ': {'乙丙丁'}}
        self.mask = SimpleNamespace(allowed={'ㄅ': {0: '甲', 1: '戊', 2: '己'}},
                                    simplified=set(), variant={})
        self.lex = SimpleNamespace(singles={'ㄅ': set('甲戊己'), 'ㄆ': set('乙庚'),
                                            'ㄇ': {'丙'}, 'ㄈ': {'丁'}}, get=self.vocab.get)
        self.p = [{'甲': -.2, '戊': -.6}, {}, {}, {}]
        self.m = {0: [-1., .5, -3.]}

    def choose(self, native=None, fixed=()):
        return layer.overlap_candidate(self.text, self.phones, native or self.text, self.p, set(fixed),
                            self.m, self.mask, self.lex)

    def test_drops_only_overlapped_pair(self):
        self.assertEqual(self.choose(), '戊乙丙丁')
        self.vocab.clear()
        self.assertEqual(self.choose(), self.text)

    def test_preserves_unique_optimum(self):
        del self.vocab['ㄆㄇㄈ']
        self.assertEqual(self.choose(), self.text)

    def test_tied_optimal_pairs_both_protected(self):
        del self.vocab['ㄆㄇㄈ']
        self.vocab['ㄆㄇ'] = {'乙丙'}
        self.assertEqual(self.choose(), self.text)
        essential = layer._essential(self.text, self.phones, self.lex)
        self.assertEqual({(a,b) for a,b,_ in essential}, {(0,2),(1,3)})

    def test_protects_even_nonoptimal_long_words(self):
        self.text += '庚'
        self.phones += ('ㄉ',)
        self.p.append({})
        self.vocab['ㄆㄇㄈㄉ'] = {'乙丙丁庚'}
        self.assertEqual(self.choose(), '戊乙丙丁庚')
        self.vocab['ㄅㄆㄇ'] = {'甲乙丙'}
        self.assertEqual(self.choose(), self.text)

    def test_active_span_cannot_be_destroyed(self):
        self.mask.allowed['ㄆ'] = {0: '乙', 1: '庚'}
        self.p[1] = {'乙': -.2, '庚': -.6}
        self.m = {1: [-1., .5]}
        self.assertEqual(self.choose(), self.text)
        self.vocab['ㄆㄇㄈ'].add('庚丙丁')
        self.assertEqual(self.choose(), self.text)

    def test_pair_can_change_when_spans_survive(self):
        self.vocab['ㄅㄆ'] = {'甲乙', '戊乙'}
        self.vocab['ㄆㄇ'] = {'乙丙'}
        self.vocab['ㄇㄈ'] = {'丙丁'}
        del self.vocab['ㄆㄇㄈ']
        self.mask.allowed['ㄆ'] = {0: '乙', 1: '庚'}
        self.p[1] = {'乙': -.2, '庚': -.6}
        self.m = {1: [-1., .5]}
        self.assertEqual(self.choose(), self.text)
        self.vocab['ㄅㄆ'].add('甲庚')
        self.assertEqual(self.choose(), '甲庚丙丁')

    def test_tied_mask_peaks_and_single_eligible_candidate(self):
        self.m[0][2] = self.m[0][1]
        self.assertEqual(self.choose(), '戊乙丙丁')
        self.p[0]['己'] = self.p[0]['戊']
        self.assertEqual(self.choose(), self.text)

    def test_no_change_inside_multi_character_word(self):
        self.vocab.clear()
        self.vocab.update({'ㄅㄆ': {'甲乙'}, 'ㄅㄆㄇ': {'甲乙丙', '甲庚丙'}})
        self.mask.allowed['ㄆ'] = {0: '乙', 1: '庚'}
        self.p[1] = {'乙': -.2, '庚': -.6}
        self.m = {1: [-1., .5]}
        self.assertEqual(self.choose(), self.text)

    def test_fixed_characters_and_shape(self):
        self.assertEqual(self.choose(fixed={0}), self.text)
        self.p.pop()
        self.assertEqual(self.choose(), self.text)
        self.p.append({})
        self.phones = self.phones[:-1]
        self.assertEqual(self.choose(), self.text)

    def test_missing_or_invalid_evidence(self):
        for scores in (None, [-1., float('nan'), 1.], [float('inf'), 1., 0.]):
            self.m[0] = scores
            self.assertEqual(self.choose(), self.text)
        self.m.clear()
        self.assertEqual(self.choose(), self.text)

    def test_tone_script_and_variant(self):
        self.mask.variant['甲'] = {'戊'}
        self.assertEqual(self.choose(), self.text)
        self.mask.variant.clear()
        self.mask.simplified.add('戊')
        self.assertEqual(self.choose(), self.text)
        self.mask.simplified.clear()
        self.lex.singles['ㄅ'].remove('戊')
        self.lex.singles['ㄅˊ'] = {'戊'}
        self.assertEqual(self.choose(), self.text)

    def test_native_allows_nonpeak_with_strong_phonetic_evidence(self):
        self.p[0] = {'甲': -2., '戊': -.5}
        self.m[0] = [.0, -1., -3.]
        self.assertEqual(self.choose(), self.text)
        self.assertEqual(self.choose('戊乙丙丁'), '戊乙丙丁')
        self.m[0][1] = -1.01
        self.assertEqual(self.choose('戊乙丙丁'), self.text)

    def test_local_threshold_and_one_positive_score(self):
        self.p[0] = {'甲': -.2, '戊': -1.21}
        self.assertEqual(self.choose(), self.text)
        self.p[0]['戊'] = -1.2
        self.assertEqual(self.choose(), '戊乙丙丁')
        self.m[0][1] = -1.
        self.assertEqual(self.choose('戊乙丙丁'), self.text)

    def test_two_competing_characters(self):
        self.p[0] = {'甲': -2., '戊': -.6, '己': -.5}
        self.m[0] = [-1., .5, -.5]
        self.assertEqual(self.choose('己乙丙丁'), self.text)

    def test_two_distinct_alterable_positions(self):
        self.text += '甲'
        self.phones += ('ㄅ',)
        self.p.append(self.p[0])
        self.vocab['ㄈㄅ'] = {'丁甲'}
        self.m[4] = self.m[0]
        self.assertEqual(self.choose(), self.text)
        self.assertEqual(self.choose(fixed={4}), '戊乙丙丁甲')

    def test_short_circuit_without_credible_alternative(self):
        self.p[0]['戊'] = -5.
        with patch.object(layer, '_essential', side_effect=AssertionError):
            self.assertEqual(self.choose(), self.text)

    def test_against_enumeration(self):
        def paths(start):
            if start == n:
                yield 0, set()
                return
            yield from paths(start+1)
            for b in range(start+2, min(n, start+8)+1):
                if (start,b) in edges:
                    for score, spans in paths(b):
                        yield score+(b-start)**2, spans | {(start,b)}
        rng = Random(131)
        for n in range(1, 12):
            text = '甲乙丙丁戊己庚辛壬癸子'[:n]
            for _ in range(30):
                edges = {(a,b) for a in range(n) for b in range(a+2, min(a+8,n)+1) if rng.random() < .35}
                words = {text[a:b]: {text[a:b]} for a,b in edges}
                lex = SimpleNamespace(get=words.get)
                answers = list(paths(0))
                optimum = max(v for v,_ in answers)
                protected = {edge for score, chosen in answers if score == optimum for edge in chosen}
                protected.update((a,b) for a,b in edges if b-a >= 3)
                self.assertEqual({(a,b)for a,b,_ in layer._essential(text, tuple(text), lex)}, protected)

    def test_original_four_gram_precedes_three_gram(self):
        counts = {'甲乙丙丁': 1, '己乙丙': 100}
        self.assertFalse(layer.supported(self.text, '己乙丙丁', lambda w: counts.get(w, 0)))
        counts['己乙丙丁'] = 2
        self.assertTrue(layer.supported(self.text, '己乙丙丁', lambda w: counts.get(w, 0)))

    def test_original_three_gram_and_unaffected_windows(self):
        counts = {'甲乙丙': 8, '戊乙丙': 2, '乙丙丁': 33}
        self.assertFalse(layer.supported(self.text, '戊乙丙丁', lambda w: counts.get(w, 0)))
        self.assertFalse(layer.supported(self.text, '戊己丙丁', lambda w: 0))
        self.assertTrue(layer.supported(self.text, '戊乙丙丁', lambda w: 0))

    def start(self, prefix='', fixed=()):
        self.vocab.clear()
        words = SimpleNamespace(lexicon=self.lex, count=lambda word: 0)
        return layer.select(self.text, self.phones, prefix, '戊乙丙丁', self.p, set(fixed),
                            self.m, self.mask, words)

    def test_empty_prefix_only(self):
        self.p[0] = {'甲': -1., '戊': -.1}
        self.assertEqual(self.start(), '戊乙丙丁')
        self.assertEqual(self.start('前句，'), self.text)
        self.assertEqual(self.start(fixed={0}), self.text)
        self.assertEqual(self.start(fixed={1}), '戊乙丙丁')

    def test_both_models_need_unique_winners(self):
        self.p[0] = {'甲': -5., '戊': -.1, '己': -.1}
        self.assertEqual(self.start(), self.text)
        self.p[0]['己'] = -1.
        self.m[0][2] = .5
        self.assertEqual(self.start(), self.text)
        self.m[0][2] = float('nan')
        self.assertEqual(self.start(), self.text)

    def test_leading_margin_is_joint(self):
        self.p[0] = {'甲': -.5, '戊': -.1}
        self.assertEqual(self.start(), self.text)
        self.p[0]['甲'] = -.6
        self.assertEqual(self.start(), '戊乙丙丁')
        self.mask.variant['甲'] = {'戊'}
        self.assertEqual(self.start(), self.text)

    def test_leading_existing_word(self):
        self.p[0] = {'甲': -1., '戊': -.1}
        args = (self.text, self.phones, '戊乙丙丁', self.p, set(), self.m, self.mask, self.lex)
        self.assertEqual(layer.first_character(*args), self.text)
        self.vocab['ㄅㄆ'].add('戊乙')
        self.assertEqual(layer.first_character(*args), '戊乙丙丁')
        self.vocab['ㄅㄆㄇ'] = {'甲乙丙'}
        self.assertEqual(layer.first_character(*args), self.text)
        self.vocab['ㄅㄆㄇ'].add('戊乙丙')
        self.assertEqual(layer.first_character(*args), self.text)

    def test_prefix_does_not_weaken_pairs(self):
        counts = {'甲乙': 1, '戊乙': 0}
        count = lambda w: counts.get(w, 0)
        self.assertFalse(layer.prefix_supported(self.text, '戊乙丙丁', '戊乙丙丁', count))
        self.assertFalse(layer.prefix_supported('甲', '戊', '戊', count))
        counts['戊乙'] = 1
        self.assertTrue(layer.prefix_supported(self.text, '戊乙丙丁', '戊乙丙丁', count))

    def test_prefix_when_native_also_disagrees_later(self):
        self.p[0] = {'甲': -1., '戊': -.1}
        self.vocab.clear()
        counts = {'甲乙': 1, '戊乙': 6}
        words = SimpleNamespace(lexicon=self.lex, count=lambda w: counts.get(w, 0))
        args = (self.text, self.phones, '', '戊乙丙己', self.p, set(), self.m, self.mask, words)
        self.assertEqual(layer.select(*args), self.text)
        counts['戊乙'] += 1
        self.assertEqual(layer.select(*args), '戊乙丙丁')
        counts.clear()
        self.assertEqual(layer.select(*args), self.text)

    def test_boundary_failure_clears_cached_decisions(self):
        from collections import Counter
        from worker import CommitRanker
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.beam = Mock(stats=Counter())
        ranker.recent = {'old': 1}
        ranker.masked = self.mask
        ranker.word_context = Mock()
        ranker.boundary_checks = True
        with patch.object(layer, 'select', side_effect=ValueError):
            actual = ranker.apply_boundaries(self.text, [], '', '', [], set(), {})
        self.assertEqual(actual, self.text)
        self.assertFalse(ranker.boundary_checks)
        self.assertFalse(ranker.recent)
        self.assertEqual(ranker.beam.stats['boundaries_disabled'], 1)


if __name__ == '__main__':
    unittest.main()
