#!/usr/bin/env python3
"""用本機模型執行環境執行。測試採合成資料，無須下載權重。"""
import io
import json
import math
from collections import Counter
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'CommitModel/worker'))
import compact_bpe
from lattice import BOUNDARY, CharacterContext, LatticePaths, Lexicon, Search, TitleIndex, matches


# 不偏好任何字的字元統計。
FLAT = SimpleNamespace(log_probability=lambda gram: 0., log_probabilities=lambda history, chars: np.zeros(len(chars)))


def service_ranker(**parts):
    """只有 serve 需要的部分。"""
    return SimpleNamespace(**{'stats': Counter(), 'searched': {}, 'drafts': {}, 'judged': {},
                              'habit': Mock(penalty=1., added=Mock(return_value=0)),
                              'prepare': Mock(), **parts})


class TemporaryFiles(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='UnifyIME-WorkerSmoke-')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)


class DataSmoke(TemporaryFiles):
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
            self.assertEqual(lexicon.singles, {'乙': {'魚', '餘'}, '乙?': {'魚', '餘'}})
            self.assertIsNone(lexicon.get('丙'))

    def test_lexicon_finds_words_with_unknown_tones(self):
        (self.root / 'phrase_map.tsv').write_text(
            'ㄉㄨㄥˋㄨˋ\t動物\t9\nㄉㄨㄥㄨ\t東屋\t1\nㄉㄨㄥˇㄨˋ\t懂霧\t2\nㄉㄨㄥㄨˊ\t冬無\t3\n')
        (self.root / 'common_map.tsv').write_text('ㄉㄨㄥ\t東\nㄉㄨㄥ\t冬\nㄉㄨㄥˋ\t動\nㄉㄨㄥˋ\t洞\nㄨ\t屋\nㄨˋ\t物\n')
        lexicon = Lexicon(self.root)
        self.assertEqual(lexicon.get('ㄉㄨㄥㄨ'), {'東屋': 1})
        self.assertEqual(lexicon.get('ㄉㄨㄥ?ㄨ?'), {'動物': 9, '東屋': 1, '懂霧': 2, '冬無': 3})
        self.assertTrue(matches('ㄉㄨㄥ?ㄨ?', 'ㄉㄨㄥˇㄨ') and not matches('ㄉㄨㄥ?ㄨ', 'ㄉㄨㄥㄨˋ'))
        # 已打的聲調仍須相符。
        self.assertEqual(lexicon.get('ㄉㄨㄥ?ㄨˋ'), {'動物': 9, '懂霧': 2})
        self.assertIsNone(lexicon.get('ㄉㄨ?ㄨ?'))
        self.assertEqual(lexicon.singles['ㄉㄨㄥ?'], {'東', '冬', '動', '洞'})
        self.assertEqual(lexicon.ranks('ㄉㄨㄥ?'), {'東': 0, '冬': 1, '動': 0, '洞': 1})
        paths = LatticePaths(FLAT, lexicon)
        posterior = [{'東': -1., '動': 0.}, {'屋': -1., '物': 0.}]
        self.assertEqual(paths.ranked(['ㄉㄨㄥ?', 'ㄨ?'], posterior, 1, Search(1., 12., 4))[0][0], '動物')

    def test_words_are_swapped_for_others_with_the_same_sound(self):
        (self.root / 'phrase_map.tsv').write_text(
            'ㄐㄧㄚˇㄧˇ\t甲乙\t9\nㄐㄧㄚˇㄧˇ\t假以\t5\nㄐㄧㄚˇㄧˇ\t甲以\t1\n')
        (self.root / 'common_map.tsv').write_text('ㄐㄧㄚˇ\t甲\nㄐㄧㄚˇ\t假\nㄧˇ\t乙\nㄧˇ\t以\n')
        paths = LatticePaths(FLAT, Lexicon(self.root))
        readings = ['ㄐㄧㄚˇ', 'ㄧˇ'] * 2
        posterior = [{'甲': 0., '假': -.1}, {'乙': 0., '以': -1.}] * 2
        swapped = lambda count: paths.swapped('甲乙甲乙', readings, posterior, '', count)
        # 不重疊的替換放在同一句，較可能的先換。
        self.assertEqual(swapped(1), ['假以假以'])
        self.assertEqual(swapped(3), ['假以假以', '甲以甲以'])
        self.assertEqual(paths.swapped('甲', readings[:1], posterior[:1], '', 3), [])

    def test_context_matches_direct_lookup(self):
        path = self.root / 'counts.bin'
        total = 1 << 48
        rows = [(1, 17), (2, 6), (3, 5), (0x10002, 8), (0x10002, 4), (0x100020003, 3),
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
                    followers = [n for other, n in rows if other >> 16 == key >> 16]
                    prior = max(count - sum(followers), 0) + 2 * len(followers) + 1
                    value = (counts.get(key, 0) + prior * value) / (sum(followers) + prior)
            self.assertEqual(context.log_probability(gram), math.log(value))
            # 一次算多個字的結果相同，包括次數很多的字和沒有出現過的字。
            history, chars = gram >> 16 & 0xffffffffffff, [gram & 0xffff, 2, 3, 5, 4]
            together = context.log_probabilities(history, ''.join(map(chr, chars)))
            for char, score in zip(chars, together.tolist()):
                self.assertAlmostEqual(score, context.log_probability(history << 16 | char), places=12)


class TitleIndexSmoke(TemporaryFiles):
    SINGLES = {'ㄌㄧˇ': {'李', '里'}, 'ㄇㄥˋ': {'夢', '孟'}, 'ㄔㄤˊ': {'嘗', '長'}, 'ㄕㄥˋ': {'盛', '勝'}}

    def index(self, names, buckets=4):
        rows = [b''] * buckets
        for name, readings in names:
            key = ' '.join(reading.rstrip('ˊˇˋ˙') for reading in readings[:3]).encode()
            rows[zlib.crc32(key) % buckets] += bytes([len(name)]) + name.encode('utf-16-le')
        offsets = np.concatenate(([0], np.cumsum([len(row) for row in rows]))).astype('<u4')
        path = self.root / 'titles.bin'
        path.write_bytes(struct.pack('<8sII', b'UTITLE01', buckets, len(names)) + offsets.tobytes() + b''.join(rows))
        return TitleIndex(path, self.SINGLES)

    def test_names_need_every_reading_to_match(self):
        phones = ['ㄌㄧˇ', 'ㄇㄥˋ', 'ㄔㄤˊ', 'ㄕㄥˋ']
        index = self.index([('李孟嘗', phones), ('夢長盛', phones[1:]), ('李孟嘗盛', phones)])
        self.assertEqual(sorted(index.spans(phones)), [(0, 3, '李孟嘗'), (0, 4, '李孟嘗盛'), (1, 4, '夢長盛')])
        # 聲調不同時不採用。
        self.assertEqual(list(index.spans(['ㄌㄧˊ', *phones[1:]])), [(1, 4, '夢長盛')])

    def test_variants_and_coverage(self):
        spans = [(0, 3, '李孟嘗'), (3, 6, '夢長盛'), (1, 4, '王王王')]
        self.assertEqual(TitleIndex.variants(None, '里孟嘗夢長勝', spans, 3),
                         ['李孟嘗夢長盛', '李孟嘗夢長勝', '里孟嘗夢長盛'])
        self.assertEqual(TitleIndex.variants(None, '李孟嘗夢長盛', spans[:2], 3), [])
        for text, expected in (('李孟嘗夢長盛', 2), ('李孟嘗夢長勝', 1), ('里孟嘗夢長勝', 0)):
            self.assertEqual(TitleIndex.coverage(text, spans), expected)
        # 重疊的名稱只計最佳的一組。
        self.assertEqual(TitleIndex.coverage('李孟嘗盛', [(0, 3, '李孟嘗'), (0, 4, '李孟嘗盛'), (1, 4, '孟嘗盛')]), 2)

    def test_damaged_index_is_rejected(self):
        self.index([('李孟嘗', ['ㄌㄧˇ', 'ㄇㄥˋ', 'ㄔㄤˊ'])])
        path = self.root / 'titles.bin'
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            TitleIndex(path, self.SINGLES)


class LatticeSmoke(TemporaryFiles):
    SEARCH = Search(sound=1.7, margin=12., width=8)

    def setUp(self):
        super().setUp()
        (self.root / 'common_map.tsv').write_text('ㄐㄧㄚˇ\t甲\nㄐㄧㄚˇ\t假\nㄧˇ\t乙\nㄧˇ\t以\n')
        (self.root / 'phrase_map.tsv').write_text('ㄐㄧㄚˇㄧˇ\t假以\t9\nㄐㄧㄚˇㄧˇ\t甲乙\t2\n')
        counts = {ord('甲'): 9, ord('乙'): 9, ord('假'): 4, ord('以'): 30,
                  ord('假') << 16 | ord('以'): 3, BOUNDARY << 16 | ord('甲'): 5, BOUNDARY: 7}
        path = self.root / 'counts.bin'
        path.write_bytes(b'UCHGRAM1' + struct.pack('<Q', 1000)
                         + np.array(list(counts.items()), dtype='<u8').tobytes())
        self.dictionary = Lexicon(self.root)
        self.lattice = LatticePaths(CharacterContext(path), self.dictionary)
        self.phones = ['ㄐㄧㄚˇ', 'ㄧˇ']
        self.posterior = [{'甲': -.2, '假': -1.8}, {'乙': -.6, '以': -.9}]

    def test_evidence_adds_up_to_the_search_score(self):
        ranked = self.lattice.ranked(self.phones, self.posterior, 8, self.SEARCH)
        self.assertEqual({word for word, _ in ranked}, {'甲乙', '甲以', '假乙', '假以'})
        for word, score in ranked:
            characters, words = self.lattice.evidence(word, self.phones, self.posterior)
            sound = sum(row[char] for row, char in zip(self.posterior, word))
            self.assertAlmostEqual(score, characters + words + 1.7 * sound)

    def test_limit_keeps_the_best_and_unknown_segments_are_rejected(self):
        ranked = self.lattice.ranked(self.phones, self.posterior, 8, self.SEARCH)
        self.assertEqual(self.lattice.ranked(self.phones, self.posterior, 1, self.SEARCH), ranked[:1])
        self.assertEqual(self.lattice.evidence('丙乙', self.phones, self.posterior)[1], -math.inf)

    def test_syllable_boundaries(self):
        from lattice import compatible
        singles = {'ㄓ': {'之'}, 'ㄨㄞˋ': {'外'}, 'ㄓㄨ': {'豬'}, 'ㄞˋ': {'愛'}}
        self.assertTrue(compatible('之外', ['ㄓ', 'ㄨㄞˋ'], singles))
        self.assertFalse(compatible('之外', ['ㄓㄨ', 'ㄞˋ'], singles))
        self.assertFalse(compatible('豬愛', ['ㄓ', 'ㄨㄞˋ'], singles))
        self.assertTrue(compatible('甲乙', self.phones, {}))

    def test_exact_missing_slot_needs_unambiguous_original_phrase(self):
        from lattice import fixed_phrases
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
        from lattice import fixed_phrases
        phones = list('甲乙丙丁戊')
        spelling = {'乙': [1], '丁': [1], '戊': [1]}
        words = {'甲乙': {'一二': 1}, '丙丁': {'三四': 1}}
        self.assertEqual(fixed_phrases(phones, '一二三四五', spelling, words), dict(enumerate('一二三四')))
        words = {'甲乙': {'一二': 1}, '乙丙': {'二三': 1}}
        self.assertIsNone(fixed_phrases(phones, '一二三四五', spelling, words))
        self.assertIsNone(fixed_phrases(phones, '一二三四五', spelling, {'甲乙': {'一二': 1}}))


def tiny_bert(path, readings):
    """寫出只有隨機權重的 4 位元編碼器，形狀與正式模型相同，字表縮小。"""
    import mlx.core as mx
    mx.random.seed(7)
    weights = {'positions': mx.random.normal((64, 768)) * 0.02}

    def layer(name, rows, columns, bias=True):
        for key, value in zip('wsz', mx.quantize(mx.random.normal((rows, columns)) * 0.02, group_size=64, bits=4)):
            weights[f'{name}.{key}'] = value
        if bias:
            weights[f'{name}.b'] = mx.zeros((rows,))

    def norm(name):
        weights[f'{name}.g'], weights[f'{name}.b'] = mx.ones((768,)), mx.zeros((768,))

    layer('words', 128, 768)
    norm('embed')
    for i in range(12):
        layer(f'{i}.qkv', 2304, 768)
        layer(f'{i}.attn', 768, 768)
        layer(f'{i}.ff', 3072, 768)
        layer(f'{i}.out', 768, 3072)
        norm(f'{i}.attn_norm')
        norm(f'{i}.out_norm')
    layer('mlm', 768, 768)
    norm('mlm_norm')
    layer('readings', readings, 768, bias=False)
    mx.save_safetensors(str(path), weights, metadata={'bits': '4', 'group': '64'})


class SyllableContextSmoke(TemporaryFiles):
    READINGS = ['', 'ㄐㄧㄚˇ', 'ㄧˇ', 'ㄅㄧㄥˇ']

    def setUp(self):
        super().setUp()
        self.weights = self.root / 'model.safetensors'
        tiny_bert(self.weights, 2 * len(self.READINGS))
        tokens = [f'[unused{i}]' for i in range(128)]
        tokens[100:104] = ['[UNK]', '[CLS]', '[SEP]', '[MASK]']
        tokens[104:111] = '甲假乙以丙前文'
        self.vocabulary = self.root / 'vocab.txt'
        self.vocabulary.write_text('\n'.join(tokens) + '\n')
        self.singles = {'ㄐㄧㄚˇ': {'甲', '假'}, 'ㄧˇ': {'乙', '以'}, 'ㄅㄧㄥˇ': {'丙', '𩰫'}, 'ㄑㄧˋ': {'𠦝', '𥏙'}}
        self.context = self.load()

    def load(self, readings=None):
        from syllable_context import SyllableContext
        return SyllableContext(self.weights, self.vocabulary, readings or self.READINGS, self.singles)

    def test_posterior_only_covers_legal_characters(self):
        rows = self.context.posterior('前文', self.READINGS[1:])
        self.assertEqual([set(row) for row in rows], [{'甲', '假'}, {'乙', '以'}, {'丙'}])
        for row in rows:
            self.assertAlmostEqual(sum(map(math.exp, row.values())), 1)

    def test_readings_and_left_text_change_the_scores(self):
        phones = ['ㄐㄧㄚˇ', 'ㄧˇ']
        base = self.context.posterior('', phones)
        self.assertNotEqual(base, self.context.posterior('前文', phones))
        other = self.context.posterior('', ['ㄐㄧㄚˇ', 'ㄅㄧㄥˇ'])
        self.assertNotEqual(base[0], other[0])

    def test_right_text_changes_the_scores(self):
        from syllable_context import RIGHT
        phones, words = ['ㄐㄧㄚˇ', 'ㄧˇ'], ['甲乙']
        for query in (lambda right: self.context.posterior('', phones, right=right),
                      lambda right: self.context.visible('', phones, words, right=right)):
            self.assertNotEqual(query(''), query('後文'))
            # 空白和超出範圍的文字不影響結果。
            self.assertEqual(query('後文'), query(' 後 文 '))
            self.assertEqual(query('後' * RIGHT), query('後' * RIGHT + '文'))

    def test_characters_missing_from_the_vocabulary_share_equal_scores(self):
        row, = self.context.posterior('', ['ㄑㄧˋ'])
        self.assertEqual(set(row), {'𠦝', '𥏙'})
        self.assertEqual(len(set(row.values())), 1)

    def test_reading_without_characters_needs_a_fixed_word(self):
        phones = ['ㄐㄧㄚˇ', 'ㄦˋ', 'ㄧˇ']
        self.assertIsNone(self.context.posterior('', phones))
        rows = self.context.posterior('', phones, {0: '甲', 1: '二'})
        self.assertEqual(rows[:2], [{'甲': 0.}, {'二': 0.}])
        self.assertEqual(set(rows[2]), {'乙', '以'})
        self.assertEqual(self.context.posterior('', phones[:2], {0: '甲', 1: '二'}), rows[:2])

    def test_visible_batch_matches_separate_queries(self):
        phones = ['ㄐㄧㄚˇ', 'ㄧˇ']
        words = ['甲乙', '假以']
        rows = [self.context.infer('前', '', phones, [word], [[0, 1]])[0] for word in words]
        expected = [sum(row[char] for row, char in zip(rows[i], word)) for i, word in enumerate(words)]
        for seen in None, {words[0]: rows[0]}, dict(zip(words, rows)):
            np.testing.assert_allclose(self.context.visible('前', phones, words, seen=seen), expected, atol=1e-3)
        self.assertEqual(self.context.visible('', phones, words, {0: '甲', 1: '乙'}), [0, 0])

    def test_average_combines_probabilities(self):
        from syllable_context import average
        row, = average([[{'甲': 0., '假': -50.}], [{'甲': -50., '假': 0.}]])
        self.assertAlmostEqual(row['甲'], math.log(.5))
        self.assertAlmostEqual(row['甲'], row['假'])

    def test_mismatched_tables_are_rejected(self):
        with self.assertRaises(ValueError):
            self.load(self.READINGS[:-1])
        self.vocabulary.write_text(self.vocabulary.read_text().replace('[MASK]', '[mask]'))
        with self.assertRaises(ValueError):
            self.load()


class CausalModelSmoke(unittest.TestCase):
    def test_package_entry_and_transformers_stay_unloaded(self):
        import subprocess
        worker = Path(__file__).resolve().parents[1] / 'CommitModel/worker'
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import causal_model; '
                'assert causal_model.make_prompt_cache; '
                'raise SystemExit(any(name in sys.modules for name in ("transformers", "mlx_lm.utils")))')
        subprocess.run([sys.executable, '-B', '-c', code, str(worker)], check=True)

    def test_missing_weights_are_reported(self):
        from causal_model import load_model
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3', 'hidden_size': 8, 'num_hidden_layers': 1, 'intermediate_size': 8,
                'num_attention_heads': 1, 'rms_norm_eps': 1e-6, 'vocab_size': 8, 'num_key_value_heads': 1,
                'max_position_embeddings': 8, 'rope_theta': 1e4, 'head_dim': 8, 'tie_word_embeddings': True}))
            with self.assertRaises(FileNotFoundError):
                load_model(Path(directory))


class SentenceModelSmoke(unittest.TestCase):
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

    def test_paced_forward_matches_the_original_model(self):
        import mlx.core as mx
        from mlx_lm.models import qwen3_5
        from causal_model import ArraysCache, KVCache
        from language import SentenceModel, select_cache_rows
        mx.random.seed(5)
        core = qwen3_5.Qwen3_5TextModel(qwen3_5.TextModelArgs.from_dict({
            'model_type': 'qwen3_5_text', 'hidden_size': 32, 'intermediate_size': 32, 'num_hidden_layers': 5,
            'num_attention_heads': 2, 'num_key_value_heads': 1, 'head_dim': 16, 'vocab_size': 16,
            'rms_norm_eps': 1e-6, 'max_position_embeddings': 64, 'full_attention_interval': 4,
            'linear_num_key_heads': 2, 'linear_num_value_heads': 2, 'linear_key_head_dim': 8,
            'linear_value_head_dim': 8, 'linear_conv_kernel_dim': 4, 'tie_word_embeddings': True}))
        model = SentenceModel.__new__(SentenceModel)
        model.core = core
        rows, picked = [[1, 2, 3], [4, 5, 6]], mx.zeros(2, dtype=mx.int32)
        expected, actual = ([ArraysCache(2) if layer.is_linear else KVCache() for layer in core.layers]
                            for _ in range(2))
        first = core(mx.array([[7, 8, 9]]), cache=expected)
        np.testing.assert_allclose(np.array(model.forward([[7, 8, 9]], actual)), np.array(first), atol=1e-5)
        second = core(mx.array(rows), cache=list(select_cache_rows(expected, picked)))
        np.testing.assert_allclose(np.array(model.forward(rows, select_cache_rows(actual, picked))),
                                   np.array(second), atol=1e-5)

        # 比較到一半可以放棄。讀前文時不檢查，結果留給後續請求。
        class Stopped(Exception):
            pass
        model.check = Mock(side_effect=Stopped)
        with patch('language.PACE', 2):
            with self.assertRaises(Stopped):
                model.forward(rows, select_cache_rows(actual, picked), model.check)
            model.check.assert_called_once()
            model.forward(rows, select_cache_rows(actual, picked))
        model.check.assert_called_once()

    def test_scores_with_and_without_continuation(self):
        import mlx.core as mx
        from language import SentenceModel
        model = SentenceModel.__new__(SentenceModel)
        table = np.random.default_rng(3).normal(size=(8, 8)).astype(np.float32)
        model.start = lambda left: ([], mx.array([[0]]))
        model.forward = lambda ids, cache, check=None: mx.array(ids)
        model.logits = lambda hidden: mx.array(table)[hidden.reshape(-1)]
        model.end_ids = mx.array([6, 7])
        chances = table - np.logaddexp.reduce(table, axis=1, keepdims=True)
        for rows in ([[1], [2]], [[1], [2, 3, 4], [2, 5]]):
            model.tokenizer = Mock(eos_token_id=0, return_value={'input_ids': rows})
            scores, endings = model.scores('', ['甲'] * len(rows))
            expected = [sum(chances[a, b] for a, b in zip([0, *row], row)) for row in rows]
            np.testing.assert_allclose(scores, expected, rtol=1e-5)
            np.testing.assert_allclose(endings, [np.logaddexp(*chances[row[-1], 6:]) for row in rows], rtol=1e-5)
        with patch('language.FOLLOWING', 2):
            model.encode = lambda text: [4, 5, 6]
            following, endings = model.scores('', ['甲'] * len(rows), '後文')
        np.testing.assert_allclose(following, expected, rtol=1e-5)
        np.testing.assert_allclose(endings, [chances[row[-1], 4] + chances[4, 5] for row in rows], rtol=1e-5)
        model.tokenizer.return_value = {'input_ids': [[1], []]}
        with self.assertRaises(ValueError):
            model.scores('', ['甲', ''])


class WorkerSmoke(TemporaryFiles):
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
        ranker = Mock(dictionary=self.split_dictionary())
        phones = list('甲乙丙丁戊己')
        native = '一二三四五六'
        with patch('worker.MAXIMUM_SYLLABLES', 3):
            ranker.predict_chunk.side_effect = ['一二參', '四五六']
            self.assertEqual(decode_clauses(ranker, '', phones, native, [[0, 6]]), native)
            ranker.predict_chunk.side_effect = ['一二參', '四五六']
            self.assertEqual(decode_clauses(ranker, '', phones, native, [[0, 3], [3, 6]]), '一二參四五六')
            ranker.predict_chunk.side_effect = ['一二參', None]
            self.assertIsNone(decode_clauses(ranker, '', phones, native, [[0, 6]]))
            ranker.predict_chunk.side_effect = ['一二參', '四五六']
            self.assertEqual(decode_clauses(ranker, '', ['，'] + phones, '，' + native, [[1, 7]]), '，' + native)

    def test_recovers_tones_only_where_the_native_word_needs_them(self):
        from lattice import recover_tones
        (self.root / 'common_map.tsv').write_text('ㄑㄩ\t區\nㄑㄩˇ\t取\nㄑㄩˋ\t去\nㄒㄧㄠ\t消\nㄒㄧㄠˋ\t笑\nㄧㄡˊ\t由\n')
        (self.root / 'phrase_map.tsv').write_text('ㄑㄩˇㄒㄧㄠ\t取消\t9\nㄑㄩˇㄒㄧㄠˋ\t取笑\t5\nㄑㄩㄧㄡˊ\t取由\t1\n')
        lex = Lexicon(self.root)
        for phones, native, expected in [
                (['ㄑㄩ', 'ㄒㄧㄠ'], '取消', ['ㄑㄩˇ', 'ㄒㄧㄠ']),
                (['ㄑㄩ', 'ㄒㄧㄠ'], '取笑', ['ㄑㄩˇ', 'ㄒㄧㄠˋ']),
                (['ㄑㄩ', 'ㄒㄧㄠ'], '區消', ['ㄑㄩ', 'ㄒㄧㄠ']),
                (['ㄑㄩˋ', 'ㄒㄧㄠ'], '取消', ['ㄑㄩˋ', 'ㄒㄧㄠ']),   # 打了聲調就不改
                (['ㄑㄩ', 'ㄧㄡˊ'], '取由', ['ㄑㄩ', 'ㄧㄡˊ']),        # 詞典異讀
                (['ㄑㄩ'], '去', ['ㄑㄩˋ']), (['ㄑㄩ'], '甲', ['ㄑㄩ'])]:
            with self.subTest(native=native, phones=phones):
                self.assertEqual(recover_tones(phones, native, lex), expected)

    def test_exact_and_recovered_readings_compete(self):
        ranker = self.ranker()
        choices = {('甲',): [(5.0, '區')], ('甲ˋ',): [(6.0, '去')]}
        ranker.choices = Mock(side_effect=lambda left, readings, native, compared, right: choices[tuple(readings)])
        with patch('worker.recover_tones', return_value=['甲ˋ']), patch('worker.TONE_PENALTY', 2):
            self.assertEqual(ranker.decode('', ['甲'], '去'), '區')
            choices['甲ˋ',] = [(7.5, '去')]
            self.assertEqual(ranker.decode('', ['甲'], '去'), '去')
            choices['甲',] = []
            self.assertEqual(ranker.decode('', ['甲'], '去'), '去')

    def test_english_words_are_context_only(self):
        from worker import decode_clauses
        ranker = Mock()
        ranker.predict_chunk.side_effect = lambda left, readings, native, right: native[::-1]
        self.assertEqual(decode_clauses(ranker, '左', ['甲', '乙', 'app', ' ', '丙', '，', '丁'],
                                        ['一', '二', 'app', ' ', '三', '，', '四'], [[0, 2], [4, 5], [6, 7]]),
                         '二一app 三，四')
        self.assertEqual([call.args for call in ranker.predict_chunk.call_args_list],
                         [('左', ['甲', '乙'], '一二', 'app 三，四'), ('左二一app ', ['丙'], '三', '，四'),
                          ('左二一app 三，', ['丁'], '四', '')])

    def test_long_clauses_see_the_rest_of_the_clause(self):
        from worker import decode_clauses
        ranker = Mock(dictionary=self.split_dictionary())
        ranker.predict_chunk.side_effect = lambda left, readings, native, right: native
        with patch('worker.MAXIMUM_SYLLABLES', 3), patch('worker.LOOKAHEAD', 2):
            decode_clauses(ranker, '', list('甲乙丙丁戊己'), '一二三四五六', [[0, 6]])
        self.assertEqual([call.args[3] for call in ranker.predict_chunk.call_args_list], ['四五', ''])

    def test_following_text_replaces_the_sentence_ending(self):
        from worker import WEIGHTS
        ranker = self.ranker()
        ranker.lattice.evidence.return_value = (0., 0.)
        ranker.context.visible.return_value = [0., 0.]
        ranker.language.scores.return_value = [0., 0.], [1., 0.]
        for right, name in ('', 'ending'), (' app', 'following'):
            first, second = ranker.scores('左', ['甲'], '', [{}], ['一', '二'], [0., 0.], [], right=right)
            self.assertAlmostEqual(first - second, WEIGHTS[name])
            self.assertEqual(ranker.language.scores.call_args.args[2], right)
            self.assertEqual(ranker.context.visible.call_args.args[-1], right)

    def ranker(self):
        from document import Document
        from worker import CommitRanker, ToneHabit
        ranker = CommitRanker.__new__(CommitRanker)
        ranker.recent, ranker.searched, ranker.drafts, ranker.stats = {}, {}, {}, Counter()
        ranker.dictionary = self.split_dictionary()
        ranker.lattice, ranker.context, ranker.language, ranker.titles = Mock(), Mock(), Mock(), Mock()
        ranker.titles.spans.return_value = []
        ranker.titles.variants.return_value = []
        ranker.titles.coverage.return_value = 0
        ranker.lattice.log_probability.return_value = -8.
        ranker.lattice.lex.singles = {}
        ranker.lattice.swapped.return_value = []
        ranker.document = Document('', ranker.lattice)
        ranker.habit = ToneHabit(ranker.dictionary.singles)
        return ranker

    def test_reuse_only_complete_unchanged_chunks(self):
        from worker import decode_clauses
        ranker = self.ranker()
        ranker.decode = Mock(side_effect=lambda left, readings, native, right: native)
        phones = ['ㄧ', 'ㄦˋ', 'ㄙㄢ']
        with patch('worker.time.monotonic', return_value=1) as clock:
            def predict(left='', syllables=phones, original='一二三', right=''):
                return ranker.predict_chunk(left, syllables, original, right)

            self.assertEqual(predict(), '一二三')
            self.assertEqual(decode_clauses(ranker, '', phones + ['，'] + phones, '一二三，一二三',
                                            [[0, 3], [4, 7]]), '一二三，一二三')
            self.assertEqual(ranker.decode.call_count, 3)
            predict(right='，一二三')
            self.assertEqual(ranker.decode.call_count, 3)
            predict('左文')
            predict(syllables=['ㄧˊ', *phones[1:]])
            predict(original='壹貳參')
            self.assertEqual(ranker.decode.call_count, 6)
            clock.return_value = 12
            predict()
            self.assertEqual(ranker.decode.call_count, 7)
            for i in range(12):
                predict(str(i))
            self.assertEqual(len(ranker.recent), 8)
            ranker.decode.side_effect = [None, '一二三']
            self.assertIsNone(predict('未完成'))
            self.assertEqual(predict('未完成'), '一二三')

    def test_typing_after_a_clause_keeps_its_answer(self):
        from worker import ENOUGH
        ranker = self.ranker()
        ranker.decode = Mock(side_effect=lambda left, readings, native, right: native)

        def count(right):
            ranker.predict_chunk('', ['ㄧ'], '一', right)
            return ranker.decode.call_count
        following = ' ai 甲乙丙丁戊'[:ENOUGH]
        self.assertEqual(count(following[:-1]), 1)
        # 後文不夠長時重新計算，夠長之後繼續增加就沿用。
        self.assertEqual(count(following), 2)
        self.assertEqual(count(following + '己'), 2)
        self.assertEqual(ranker.draft('', ['ㄧ'], '一', following + '己庚'), ('一', True))
        # 前面的字改變或縮短時不沿用。
        self.assertEqual(count('，' + following), 3)
        self.assertEqual(count(following[:-2]), 4)

    def test_choice_uses_every_weighted_score(self):
        from worker import WEIGHTS
        ranker = self.ranker()
        posterior = [{'一': -.1}, {'二': -.2, '貳': -1.}]
        ranker.context.posterior.return_value = posterior
        ranker.lattice.ranked.return_value = [('一貳', 0.), ('一二', -1.)]
        ranker.lattice.evidence.return_value = (0., 0.)
        ranker.context.visible.return_value = [0., 0.]
        ranker.language.scores.return_value = ([0., 0.], [0., 0.])

        def choose(native='一貳'):
            return ranker.decode('左文', ['甲', '乙'], native)

        # 讀音語境偏好「二」，與原組字相同的字另有加分。
        self.assertGreater(WEIGHTS['native'], WEIGHTS['sound'] * .8)
        self.assertEqual(choose(), '一貳')
        self.assertEqual(choose('一二'), '一二')
        same = [0., 0.]
        for function, name, values in [
                (ranker.language.scores, 'language', lambda behind: (behind, same)),
                (ranker.language.scores, 'ending', lambda behind: (same, behind)),
                (ranker.context.visible, 'visible', lambda behind: behind)]:
            with self.subTest(name=name):
                usual = function.return_value
                function.return_value = values([-1 / WEIGHTS[name], 0.])
                self.assertEqual(choose(), '一二')
                function.return_value = usual

    def test_hopeless_candidates_skip_the_language_model(self):
        from worker import CLOSE, WEIGHTS
        ranker = self.ranker()
        ranker.lattice.evidence.return_value = (0., 0.)
        ranker.language.scores.side_effect = lambda left, words, right: ([0.] * len(words), [0.] * len(words))
        words = ['一二', '一貳', '一兒']

        def score(*behind, compared=False):
            ranker.language.scores.reset_mock()
            ranker.context.visible.return_value = [-value / WEIGHTS['visible'] for value in behind]
            return ranker.scores('', ['甲', '乙'], '', [{}, {}], words, [0., 0., 0.], [], compared=compared)

        result = score(0., CLOSE - .1, CLOSE + .1)
        self.assertEqual(ranker.language.scores.call_args.args[1], words[:2])
        self.assertAlmostEqual(result[1], .1 - CLOSE)
        self.assertEqual(result[2], -math.inf)
        # 只剩一個候選時不必執行，但要和其他讀音比較時仍須有完整的分數。
        self.assertEqual(score(0., CLOSE + 1, CLOSE + 1)[1:], [-math.inf] * 2)
        ranker.language.scores.assert_not_called()
        score(0., CLOSE + 1, CLOSE + 1, compared=True)
        self.assertEqual(ranker.language.scores.call_args.args[1], words[:1])

    def test_language_model_does_not_choose_between_spellings(self):
        ranker = self.ranker()
        ranker.lattice.evidence.return_value = (0., 0.)
        ranker.context.visible.return_value = [0., -1., -2.]
        ranker.language.scores.side_effect = lambda left, words, right: (
            [{'月台': -9., '月臺': 0., '月抬': -1.}[word] for word in words], [0.] * len(words))

        def score(words, **options):
            return ranker.scores('', ['甲', '乙'], '', [{}, {}], words, [0.] * len(words), [], **options)

        result = score(['月台', '月臺', '月抬'], compared=False)
        self.assertEqual(max(result), result[0])
        self.assertGreater(result[1], result[2])
        ranker.context.visible.return_value = [0., -1.]
        ranker.language.scores.reset_mock()
        result = score(['月台', '月臺'], compared=False)
        self.assertGreater(result[0], result[1])
        ranker.language.scores.assert_not_called()

    def test_legal_original_is_always_compared(self):
        ranker = self.ranker()
        ranker.context.posterior.return_value = [{'一': 0.}, {'貳': -.1, '二': -4.}]
        ranker.lattice.ranked.return_value = [('一貳', 0.)]
        ranker.scores = Mock(return_value=[0., 1.])
        self.assertEqual(ranker.decode('', ['甲', '乙'], '一二'), '一二')
        self.assertEqual(ranker.scores.call_args.args[4], ['一貳', '一二'])
        # 不合讀音的原組字不列入比較，只剩一個候選時不必再計分。
        ranker.scores.reset_mock()
        self.assertEqual(ranker.decode('', ['甲', '乙'], '一五'), '一貳')
        ranker.scores.assert_not_called()

    def test_clear_lead_skips_the_later_models(self):
        from worker import CONFIDENT
        ranker = self.ranker()
        ranker.scores = Mock(return_value=[0., 1.])
        ranker.lattice.ranked.return_value = [('一貳', 0.), ('一二', -1.)]
        for gap, expected, calls in ((CONFIDENT + .1, '一貳', 0), (CONFIDENT - .1, '一二', 1)):
            with self.subTest(gap=gap):
                ranker.context.posterior.return_value = [{'一': 0.}, {'貳': 0., '二': -gap}]
                self.assertEqual(ranker.decode('', ['甲', '乙'], '一貳'), expected)
                self.assertEqual(ranker.scores.call_count, calls)

    def test_names_join_the_comparison_even_with_a_clear_lead(self):
        ranker = self.ranker()
        ranker.context.posterior.return_value = [{'一': 0.}, {'貳': 0., '二': -20.}]
        ranker.lattice.ranked.return_value = [('一貳', 0.)]
        ranker.titles.variants.return_value = ['一二']
        ranker.scores = Mock(return_value=[0., 1.])
        self.assertEqual(ranker.decode('', ['甲', '乙'], '一貳'), '一二')
        self.assertEqual(ranker.scores.call_args.args[4], ['一貳', '一二'])

    def test_reading_without_single_characters_keeps_its_original_word(self):
        ranker = self.ranker()
        (self.root / 'phrase_map.tsv').write_text('子丑\t七八\t1\n')
        ranker.dictionary = Lexicon(self.root)
        posterior = [{'七': 0.}, {'八': 0.}, {'四': 0.}]
        ranker.context.posterior.side_effect = [None, posterior]
        ranker.lattice.ranked.return_value = [('柒八四', 2.), ('七八四', 1.)]
        self.assertEqual(ranker.decode('', ['子', '丑', '丁'], '七八四'), '七八四')
        ranker.context.posterior.assert_called_with('', ['子', '丑', '丁'], {0: '七', 1: '八'}, '')
        ranker.context.posterior.side_effect = [None]
        self.assertIsNone(ranker.decode('', ['子', '丑', '丁'], '柒捌四'))

    def test_document_remembers_earlier_words(self):
        from document import LENGTH, Document
        common = {'的': -3., '石': -7.}
        lattice = SimpleNamespace(lex=SimpleNamespace(singles={'ㄧㄡˇ': {'有', '黝'}, 'ㄌㄧㄢˊ': {'連', '簾'}, 'ㄕˊ': {'時', '石'}}),
                                  log_probability=lambda gram: common.get(chr(gram & 0xffff), -9.))
        document = Document('有的黝簾石的' + '，' * 10, lattice)
        phones = ['ㄧㄡˇ', 'ㄌㄧㄢˊ', 'ㄕˊ']
        self.assertEqual(document.spans(phones), {(0, 2, '黝簾'), (0, 3, '黝簾石'), (1, 3, '簾石')})
        # 整詞的三個字都不同也能換回，讀音不符的片段不採用。
        posterior = [{'有': 0., '黝': -9.}, {'連': 0., '簾': -9.}, {'時': 0., '石': -3.}]
        best = document.variants('有連時', phones, posterior, lambda word: document.agreement(word)[0])
        self.assertEqual(best[0], '黝簾石')
        self.assertNotIn('有連時', best)
        # 太常見的字重複出現不加分，越少見加分越多。
        self.assertEqual(document.agreement('的')[1], 0)
        self.assertGreater(document.agreement('黝')[1], document.agreement('石')[1])
        self.assertEqual(document.agreement('連'), (0, 0))
        # 只看最近的前文。
        self.assertEqual(Document('黝簾石' + '，' * LENGTH, lattice).spans(phones), set())
        self.assertEqual(Document('', lattice).variants('有連時', phones, posterior, len), [])

    def test_earlier_words_join_the_comparison(self):
        ranker = self.ranker()
        ranker.lattice.lex.singles = {'甲': {'一', '壹'}, '乙': {'二', '貳'}}
        ranker.lattice.ranked.return_value = [('一二', 0.)]
        ranker.lattice.evidence.return_value = 0., 0.
        ranker.context.posterior.return_value = [{'一': 0., '壹': -3.}, {'二': 0., '貳': -3.}]
        query = ['甲', '乙'], '一二'
        self.assertTrue(ranker.find('沒有相同的詞', *query).clear)
        found = ranker.find('大寫壹貳', *query)
        self.assertEqual(found.words[:2], ['一二', '壹貳'])
        self.assertFalse(found.clear)
        ranker.language.scores.return_value = [0.] * len(found.words), [0.] * len(found.words)
        ranker.context.visible.return_value = [0.] * 2
        self.assertEqual(ranker.decode('大寫壹貳', *query), '壹貳')

    def test_clauses_keep_the_whole_document_context(self):
        from document import LENGTH
        from worker import decode_clauses
        ranker = SimpleNamespace(predict_chunk=Mock(side_effect=lambda left, readings, native, right: native), dictionary={})
        decode_clauses(ranker, '前' * (LENGTH + 9), ['甲', '乙'], ['一', '二'], [[0, 2]])
        self.assertEqual(ranker.predict_chunk.call_args.args[0], '前' * LENGTH)

    def test_tone_habit_follows_the_committed_text(self):
        from worker import ToneHabit
        singles = {'ㄉㄨㄥ': {'東'}, 'ㄉㄨㄥ?': {'東', '動'}, 'ㄨˋ': {'物'}, 'ㄨˋ?': {'物'}}
        phones = ['ㄉㄨㄥ', 'app', '，', 'ㄨˋ']
        toned, toneless = ToneHabit(singles), ToneHabit(singles)
        self.assertLess(toned.penalty, ToneHabit.SETTLED)
        for _ in range(30):
            toned.learn(phones, ['東', 'app', '，', '物'])
            toneless.learn(phones, ['動', 'app', '，', '物'])
        self.assertGreater(toned.penalty, ToneHabit.SETTLED)
        self.assertEqual(toneless.penalty, .8)
        # 改變習慣後，幾次就會重新考慮省略聲調。
        for _ in range(5):
            toned.learn(phones, ['動', 'app', '，', '物'])
        self.assertLess(toned.penalty, ToneHabit.SETTLED)
        # 打過聲調、標點和讀音不符的字不計算。
        before = toned.omitted, toned.total
        toned.learn(['ㄨˋ', '，', '', 'ㄉㄨㄥ'], ['物', '，', '', '西'])
        self.assertEqual((toned.omitted, toned.total), before)

    def test_committed_text_updates_the_habit_once(self):
        ranker = service_ranker(draft=lambda *query: ('三二一', True))
        sent = [{'readings': ['甲', '乙'], 'units': ['一', '二']}, {'readings': ['丙'], 'units': ['三']}]
        self.serve(ranker, json.dumps({**self.GOOD, 'committed': sent}), json.dumps(self.GOOD))
        self.assertEqual([call.args for call in ranker.habit.learn.call_args_list],
                         [(['甲', '乙'], ['一', '二']), (['丙'], ['三'])])

    def test_toneless_candidates_depend_on_the_habit(self):
        from worker import ToneHabit
        ranker = self.ranker()
        ranker.dictionary.singles.update({'ㄉㄨㄥ': {'東'}, 'ㄉㄨㄥ?': {'東', '動'}, 'ㄨˋ': {'物'}, 'ㄨˋ?': {'物'}})
        ranker.habit = ToneHabit(ranker.dictionary.singles)
        query = '', ['ㄉㄨㄥ', 'ㄨˋ'], '東物'
        self.assertEqual(ranker.loosened(query[1]), ['ㄉㄨㄥ?', 'ㄨˋ'])
        self.assertIsNone(ranker.loosened(['ㄨˋ', '甲']))
        ranker.lattice.evidence.return_value = 0., 0.
        ranker.lattice.ranked.side_effect = lambda readings, *_: (
            [('動物', 0.), ('東物', 0.)] if 'ㄉㄨㄥ?' in readings else [('東物', 0.)])
        ranker.context.posterior.side_effect = lambda left, readings, fixed=None, right='': (
            [{'東': -.1, '動': -.1}, {'物': 0.}] if 'ㄉㄨㄥ?' in readings else [{'東': 0.}, {'物': 0.}])
        ranker.context.look.side_effect = lambda left, readings, words, free, right: [
            ranker.context.posterior(left, readings) for _ in words]
        for gain, answer in (1, '東物'), (9, '動物'):
            ranker.recent.clear()
            ranker.scores = Mock(side_effect=lambda *query: [score - penalty for score, penalty in zip([gain, 0.], query[-2])])
            ranker.habit.omitted, ranker.habit.total = 1., 10.
            self.assertFalse(ranker.draft(*query)[1])
            self.assertEqual(ranker.decode(*query), answer)
        # 一向打全聲調時，不搜尋省略聲調的候選。
        ranker.habit.omitted, ranker.habit.total = .1, 60.
        ranker.searched.clear()
        ranker.lattice.ranked.reset_mock()
        self.assertEqual(ranker.decode(*query), '東物')
        self.assertEqual([call.args[0] for call in ranker.lattice.ranked.call_args_list], [query[1]])

    def test_second_look_adds_candidates(self):
        from worker import ToneHabit
        ranker = self.ranker()
        ranker.dictionary.singles.update({'ㄉㄨㄥ': {'東'}, 'ㄉㄨㄥ?': {'東', '動', '洞'}, 'ㄨˋ': {'物'}, 'ㄨˋ?': {'物'}})
        ranker.habit = ToneHabit(ranker.dictionary.singles)
        ranker.habit.omitted, ranker.habit.total = 4., 10.
        ranker.midway = Mock()
        ranker.lattice.evidence.return_value = 0., 0.
        ranker.context.posterior.return_value = [{'東': -1., '動': -1., '洞': -5.}, {'物': 0.}]
        ranker.context.look.side_effect = lambda left, readings, words, free, right: [
            [{'東': -9., '動': -9., '洞': 0.}, {'物': 0.}] for _ in words]
        ranker.lattice.ranked.side_effect = [[('動物', 0.), ('東物', -1.)], *[[('洞物', 0.), ('動物', -1.)]] * 2]
        ranker.lattice.swapped.return_value = ['東屋']
        ranker.scores = Mock(side_effect=lambda left, readings, native, posterior, words, *_: [
            9. * (word == '洞物') for word in words])
        self.assertEqual(ranker.decode('', ['ㄉㄨㄥ', 'ㄨˋ'], '東物'), '洞物')
        # 第二次重看第一名和換掉其中的詞的整句。替換依整句遮住時的預測挑選，不受選錯的字影響。
        self.assertEqual([call.args[2] for call in ranker.context.look.call_args_list],
                         [['動物', '東物'], ['洞物', '東屋']])
        text, _, posterior, *_ = ranker.lattice.swapped.call_args.args
        self.assertEqual((text, posterior), ('洞物', ranker.context.posterior.return_value))
        # 讀音分數改用重看後的預測，第一次重看後先回報當時最好的候選。
        words, sounds = ranker.scores.call_args.args[4:6]
        self.assertEqual(words, ['動物', '東物', '洞物'])
        for sound, expected in zip(sounds, (-9., -9., 0.)):
            self.assertAlmostEqual(sound, expected)
        self.assertEqual([call.args for call in ranker.midway.call_args_list], [('洞物',)])

    def test_toneless_draft_with_a_clear_lead_is_final(self):
        from worker import BEHIND, TONELESS_DRAFT_WEIGHTS, ToneHabit
        ranker = self.ranker()
        ranker.dictionary.singles.update({'ㄉㄨㄥ': {'東'}, 'ㄉㄨㄥ?': {'東', '動'}, 'ㄨˋ': {'物'}, 'ㄨˋ?': {'物'}})
        ranker.habit = ToneHabit(ranker.dictionary.singles)
        ranker.lattice.ranked.return_value = [('動物', 0.), ('東物', -1.)]
        ranker.context.posterior.return_value = [{'東': 0., '動': 0.}, {'物': 0.}]
        ranker.context.look.side_effect = lambda left, readings, words, free, right: [
            [{'東': 0., '動': 0.}, {'物': 0.}] for _ in words]
        ranker.scores = Mock(return_value=[1., 0.])
        native, lowest = TONELESS_DRAFT_WEIGHTS['native'], ToneHabit.LOWEST
        # 省略聲調的習慣明確時，領先夠多就直接採用。
        ranker.habit.omitted, ranker.habit.total = 9., 10.
        for lead, final in (BEHIND - .1, False), (BEHIND + .1, True):
            with self.subTest(lead=lead):
                self.toneless_lead(ranker, lead + lowest + native)
                self.assertEqual(ranker.draft('', ['ㄉㄨㄥ', 'ㄨˋ'], '東物'), ('動物', final))
                self.assertEqual(ranker.decode('', ['ㄉㄨㄥ', 'ㄨˋ'], '東物'), '動物')
                self.assertEqual(ranker.context.look.called, not final)
        # 習慣還不明確時，不因為扣分較高就認定使用者打的是第一聲。
        ranker.habit = ToneHabit(ranker.dictionary.singles)
        self.toneless_lead(ranker, native + lowest - BEHIND + .1)
        self.assertGreater(ranker.habit.penalty - lowest, .2)
        self.assertFalse(ranker.toneless('', ['ㄉㄨㄥ', 'ㄨˋ'], ['ㄉㄨㄥ?', 'ㄨˋ'], '東物', False)[1])

    def toneless_lead(self, ranker, gap):
        """「動物」的字元分數比「東物」多 gap，不含原組字的加分和補聲調的扣分。"""
        from worker import TONELESS_DRAFT_WEIGHTS
        ranker.recent.clear()
        ranker.searched.clear()
        ranker.context.look.reset_mock()
        gap /= TONELESS_DRAFT_WEIGHTS['characters']
        ranker.lattice.evidence.side_effect = lambda word, *_: (-gap * (word == '東物'), 0.)

    def test_later_models_only_see_close_candidates(self):
        from worker import BEHIND, DRAFT_WEIGHTS
        ranker = self.ranker()
        ranker.midway = Mock()
        ranker.lattice.evidence.return_value = 0., 0.
        ranker.context.visible.side_effect = lambda left, readings, words, *_: [-4. * (word == '一二') for word in words]
        ranker.language.scores.side_effect = lambda left, words, right: ([0.] * len(words), [0.] * len(words))
        far = (BEHIND + .1) / DRAFT_WEIGHTS['sound']
        score = lambda sounds, **options: ranker.scores(
            '', ['甲', '乙'], '', [{}, {}], ['一二', '一貳', '壹貳'][:len(sounds)], sounds, [], **options)
        result = score([0., -.1, -far - .1], compared=False)
        self.assertEqual(ranker.context.visible.call_args.args[2], ['一二', '一貳'])
        self.assertEqual(result[2], -math.inf)
        # 檢查後的答案不同時，在語言模型計算前先回報。
        self.assertEqual([call.args[0] for call in ranker.midway.call_args_list], ['一二', '一貳'])
        # 只剩一個候選時，不執行後面的模型。
        ranker.context.visible.reset_mock()
        self.assertEqual(score([0., -far], compared=False), [0., -math.inf])
        ranker.context.visible.assert_not_called()
        # 還要和其他讀音比較時，仍須算出分數，途中也不回報。
        ranker.midway.reset_mock()
        self.assertTrue(math.isfinite(score([0., -far], compared=True)[0]))
        ranker.midway.assert_not_called()

    def test_better_answers_are_reported_on_the_way(self):
        def decode(left, readings, native, right):
            for text in (native, native[::-1], native[::-1]):
                ranker.midway(text)
            return native[::-1]

        ranker = service_ranker(predict_chunk=decode, dictionary={},
                                draft=lambda left, readings, native, right: (native, False))
        request = json.dumps({'left': '', 'readings': list('甲乙，丙丁'), 'baseline': list('一二，三四'),
                              'clauses': [[0, 2], [3, 5]]})
        # 還沒算到的子句採用初步結果，同樣的答案不重複回報。
        self.assertEqual(self.serve(ranker, request, 'rank'), [
            {'draft': '一二，三四'}, {'progress': '二一，三四'}, {'progress': '二一，四三'}, {'text': '二一，四三'}])

    def test_draft_shares_its_search_with_the_ranking(self):
        from worker import CONFIDENT, draft_clauses, decode_clauses
        ranker = self.ranker()
        ranker.lattice.ranked.return_value = [('一貳', 0.), ('一二', -1.)]
        ranker.lattice.evidence.return_value = 0., 0.
        ranker.scores = Mock(return_value=[0., 1.])
        query = '', ['甲', '乙'], ['一', '貳'], [[0, 2]]
        ranker.context.posterior.return_value = [{'一': 0.}, {'貳': 0., '二': -CONFIDENT + .1}]
        self.assertEqual(draft_clauses(ranker, *query), ('一貳', False))
        ranker.scores.assert_not_called()
        self.assertEqual(decode_clauses(ranker, *query), '一二')
        self.assertEqual(ranker.lattice.ranked.call_count, 1)
        # 決選後的答案可直接回覆，不再搜尋。
        self.assertEqual(draft_clauses(ranker, *query), ('一二', True))
        self.assertEqual(ranker.lattice.ranked.call_count, 1)
        # 第一名明顯領先時，初步結果就是最終答案。
        ranker.recent.clear()
        ranker.context.posterior.return_value = [{'一': 0.}, {'貳': 0., '二': -CONFIDENT - .1}]
        self.assertEqual(draft_clauses(ranker, *query), ('一貳', True))
        self.assertEqual(decode_clauses(ranker, *query), '一貳')
        self.assertEqual(ranker.scores.call_count, 1)

    def test_draft_weighs_every_candidate(self):
        from worker import DRAFT_WEIGHTS
        ranker = self.ranker()
        ranker.lattice.ranked.return_value = [('一貳', 0.), ('一二', -1.)]
        ranker.lattice.evidence.return_value = 0., 0.
        for gap, answer in (DRAFT_WEIGHTS['native'] + .1, '一貳'), (DRAFT_WEIGHTS['native'] - .1, '一二'):
            ranker.searched.clear()
            ranker.context.posterior.return_value = [{'一': 0.}, {'貳': 0., '二': -gap / DRAFT_WEIGHTS['sound']}]
            self.assertEqual(ranker.draft('', ['甲', '乙'], '一二'), (answer, False))
        ranker.language.scores.assert_not_called()

    def test_draft_considers_recovered_tones(self):
        from document import Document
        ranker = self.ranker()
        item = lambda word, sound: SimpleNamespace(readings=[], words=[word], sounds=[sound], posterior=[], clear=True,
                                                   spans=[], document=Document('', ranker.lattice))
        found = {('甲',): item('區', 0.), ('甲ˋ',): item('去', 0.)}
        ranker.find = Mock(side_effect=lambda left, readings, native, right: found[tuple(readings)])
        ranker.lattice.evidence.side_effect = lambda word, readings, posterior: ({'區': -20., '去': 0.}[word], 0.)
        with patch('worker.recover_tones', return_value=['甲ˋ']):
            self.assertEqual(ranker.draft('', ['甲'], '去'), ('去', False))
            ranker.lattice.evidence.side_effect = lambda word, readings, posterior: (0., 0.)
            self.assertEqual(ranker.draft('', ['甲'], '乙'), ('區', False))
            found['甲',] = None
            self.assertEqual(ranker.draft('', ['甲'], '去'), ('去', False))

    def serve(self, ranker, *lines):
        from worker import serve
        output = io.StringIO()
        with patch('sys.stdin', io.StringIO('\n'.join(lines))), patch('sys.stdout', output):
            serve(ranker, False)
        first, *answers = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(first, {'ready': True})
        return answers

    GOOD = {'left': '', 'readings': list('甲乙丙'), 'baseline': list('一二三'), 'clauses': [[0, 3]]}

    def test_answers_take_priority_over_background_work(self):
        import ctypes
        from concurrent.futures import ThreadPoolExecutor
        from worker import INTERFACE_PRIORITY, prioritize_thread
        system = ctypes.CDLL(None)
        system.mach_thread_self.restype = ctypes.c_uint

        def priority():
            # mach/thread_info.h 的 THREAD_EXTENDED_INFO，基本優先權是兩個 64 位元時間之後的第七個整數。
            info, size = (ctypes.c_int * 28)(), ctypes.c_uint(28)
            self.assertEqual(system.thread_info(system.mach_thread_self(), 5, info, ctypes.byref(size)), 0)
            return info[4 + 6]

        def raised():
            before = priority()
            prioritize_thread()
            return before, priority()

        # 另開執行緒，不影響其他測試。
        with ThreadPoolExecutor(1) as pool:
            before, after = pool.submit(raised).result()
        self.assertEqual((before, after), (31, 31 + INTERFACE_PRIORITY))

    def test_superseded_ranking_stops_early(self):
        from worker import serve
        started, stopped, answered = threading.Event(), threading.Event(), threading.Event()
        request = json.dumps(self.GOOD)

        def lines():
            yield from (request, 'rank')
            started.wait(5)
            yield 'stop'
            stopped.set()
            # 前一個請求已回覆後才到的 stop，不影響下一個請求。
            answered.wait(5)
            yield from ('stop', request, 'rank')

        def decode(left, readings, native, right):
            if not started.is_set():
                started.set()
                stopped.wait(5)
                try:
                    ranker.check()
                finally:
                    answered.set()
                self.fail('已取消的決選沒有停止')
            ranker.check()
            return native[::-1]

        ranker = service_ranker(predict_chunk=decode,
                                draft=lambda left, readings, native, right: (native, False))
        output = io.StringIO()
        with patch('sys.stdin', lines()), patch('sys.stdout', output):
            serve(ranker, False)
        self.assertEqual([json.loads(line) for line in output.getvalue().splitlines()[1:]],
                         [{'draft': '一二三'}, {'text': None}, {'draft': '一二三'}, {'text': '三二一'}])
        self.assertEqual(ranker.stats['stopped'], 1)

    def test_context_is_read_while_waiting_for_the_next_request(self):
        from worker import serve
        # 還要計算最終結果時，不先讀前文。
        handled = threading.Event()
        prepared = []

        def prepare(left):
            prepared.append(left)
            handled.set()

        def lines():
            yield from (json.dumps({**self.GOOD, 'left': '甲'}), 'rank')
            handled.wait(5)

        def predict(left, readings, native, right):
            self.assertEqual(prepared, [])
            return native[::-1]

        ranker = service_ranker(predict_chunk=predict,
                                draft=lambda left, readings, native, right: (native, False), prepare=prepare)
        with patch('sys.stdin', lines()), patch('sys.stdout', io.StringIO()):
            serve(ranker, False)
        self.assertEqual(prepared, ['甲'])

    def test_split_choice_is_kept_while_typing_on(self):
        def request(tail, score=0., left=''):
            return json.dumps({
                'left': left, 'readings': ['甲', '乙', *tail], 'baseline': ['的', '摸', *tail], 'clauses': [[0, 2 + len(tail)]],
                'alternatives': [{'readings': ['甲', ' ', 'ai', ' ', *tail], 'baseline': ['的', ' ', 'ai', ' ', *tail],
                                  'clauses': [[0, 1], [4, 4 + len(tail)]], 'score': score}]})

        def scores(left, texts):
            return [-2. * ('摸' in text) for text in texts], [0.] * len(texts)

        # 其他切法的語言模型分數高 1 分，再加上詞頻分數。
        for first, score, known in (('丙丁', 2., True), ('丙', 2., False), ('丙丁', .5, False)):
            language = SimpleNamespace(scores=Mock(side_effect=scores))
            ranker = service_ranker(language=language, draft=lambda left, readings, native, right: (native, False),
                                    predict_chunk=lambda left, readings, native, right: native)
            self.serve(ranker, request(first, score), 'rank', 'rank')
            language.scores.assert_called_once()
            answers = self.serve(ranker, request('丙丁戊', score), 'rank')
            text = '的 ai 丙丁戊'
            # 沿用時第一次回覆就採用該切法，不必再執行語言模型。
            self.assertEqual(answers, [{'draft': text, 'choice': 1}, {'text': text, 'choice': 1}] if known else
                             [{'draft': '的摸丙丁戊'}, {'draft': text, 'choice': 1}])
            self.assertEqual(language.scores.call_count, 1 if known else 2)
            # 前文不同時重新比較。
            self.serve(ranker, request('丙丁戊', score, '己'), 'rank')
            self.assertEqual(language.scores.call_count, 2 if known else 3)

    def test_invalid_requests_do_not_stop_the_service(self):
        ranker = service_ranker(draft=lambda left, readings, native, right: (native[::-1], True))
        good = self.GOOD
        answers = self.serve(ranker, '不是 JSON', json.dumps({**good, 'baseline': list('一二')}),
                             json.dumps({**good, 'baseline': '一二三'}), json.dumps({**good, 'clauses': [[2, 2]]}),
                             json.dumps({**good, 'baseline': ['一', 'app', '三']}), 'rank', json.dumps(good))
        self.assertEqual(answers, [*[{'text': None}] * 6, {'text': '三二一'}])

    def test_ranking_runs_only_when_requested(self):
        ranker = service_ranker(draft=lambda left, readings, native, right: (native[::-1], False),
                                predict_chunk=Mock(side_effect=lambda left, readings, native, right: native))
        first, second = json.dumps(self.GOOD), json.dumps({**self.GOOD, 'baseline': list('四五六')})
        # 第一個請求被取代，只有第二個需要最終結果。重複的指令不會再算一次。
        self.assertEqual(self.serve(ranker, first, second, 'rank', 'rank'),
                         [{'draft': '三二一'}, {'draft': '六五四'}, {'text': '四五六'}, {'text': None}])
        self.assertEqual(ranker.predict_chunk.call_count, 1)

    def test_language_model_chooses_between_competing_splits(self):
        # 「的摸能力」的按鍵也可以是「的 ai 能力」。英文大小寫取分數較高的寫法。
        good = {'left': '', 'readings': list('甲乙丙'), 'baseline': list('的摸能'), 'clauses': [[0, 3]]}
        split = {'readings': ['甲', ' ', 'ai', ' ', '丙'], 'baseline': ['的', ' ', 'ai', ' ', '能'], 'clauses': [[0, 1], [4, 5]]}
        values = {'的摸能': -20., '的 AI 能': -12., '的 ai 能': -30.}
        for gap, penalty, choice in (-3.9, 1., 1), (-4.1, 1., 0), (-7.9, 5., 1), (-8.1, 5., 0):
            scores = Mock(side_effect=lambda left, texts: ([values[text] for text in texts], [0.] * len(texts)))
            # 原切法的初步結果已經確定，仍要和其他切法比較。「摸」需要補聲調，一向打全聲調的人另外扣 4 分。
            habit = Mock(penalty=penalty, added=lambda text, readings: text.count('摸'))
            ranker = service_ranker(language=SimpleNamespace(scores=scores), habit=habit,
                                    draft=lambda left, readings, native, right: (native, True),
                                    predict_chunk=lambda left, readings, native, right: native)
            request = json.dumps({**good, 'alternatives': [{**split, 'score': gap}]})
            # 挑出切法後先回初步結果，再計算最終結果。
            chosen = {'choice': 1} if choice else {}
            text = '的 ai 能' if choice else '的摸能'
            self.assertEqual(self.serve(ranker, request, 'rank', 'rank', 'rank'),
                             [{'draft': '的摸能'}, {'draft': text, **chosen}, {'text': text, **chosen}, {'text': None}])
            self.assertEqual(scores.call_args.args, ('', list(values)))
        # 讀音相同的子句沿用原切法的結果，只替不同的部分選字。
        draft = Mock(side_effect=lambda left, readings, native, right: (native, True))
        ranker = service_ranker(draft=draft,
                                language=SimpleNamespace(scores=lambda left, texts: ([0.] * len(texts),) * 2))
        first = {'left': '', 'readings': ['甲', ' ', 'ai', ' ', '乙', '丙'], 'baseline': ['的', ' ', 'ai', ' ', '能', '力'],
                 'clauses': [[0, 1], [4, 6]]}
        other = {'readings': ['甲', ' ', 'aiu', ' ', '丙'], 'baseline': ['的', ' ', 'aiu', ' ', '力'], 'clauses': [[0, 1], [4, 5]]}
        self.serve(ranker, json.dumps({**first, 'alternatives': [{**other, 'score': -1}]}), 'rank')
        self.assertEqual([call.args[1] for call in draft.call_args_list], [['甲'], ['乙', '丙'], ['丙']])
        # 沒有其他切法時，不必執行語言模型。
        scores.reset_mock()
        self.assertEqual(self.serve(ranker, json.dumps(good)), [{'text': '的摸能'}])
        self.assertEqual(self.serve(ranker, json.dumps({**good, 'alternatives': [{**split, 'baseline': ['的']}]})), [{'text': None}])
        scores.assert_not_called()


if __name__ == '__main__':
    unittest.main()
