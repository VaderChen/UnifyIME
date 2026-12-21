"""以專用注音模型計算每個合法漢字的後驗分數。"""
import json
import math
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

TONES = {'ˊ': 2, 'ˇ': 3, 'ˋ': 4, '˙': 5}
TONE_STRIP = str.maketrans('', '', ''.join(TONES))


class Pumpkin:
    def __init__(self, assets, vocabulary, candidates):
        directory = assets / 'pumpkin/onnx/slim'
        vocab = json.loads((directory/'unified_vocab.json').read_text())
        self.tokens = Tokenizer.from_file(str(directory/'tokenizer.json'))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.graph = ort.InferenceSession(str(directory/'laya.one.next.slim.onnx'), options,
                                          providers=['CPUExecutionProvider'])
        self.max_slots = vocab['max_slots']
        self.characters = vocab['chars']
        self.chars = {c:i for i,c in enumerate(self.characters)}
        units = {tag:i for i,tag in enumerate(vocab['units'])}
        self.tag = self.encode(vocab['ml']['lang_tags']['zh-Hant'])
        self.prefix = vocab['context_prefix']
        self.phones = {}
        source = assets / 'mcbopomofo-reference/BPMFBase.txt'
        for line in source.read_text().splitlines():
            fields = line.split()
            if len(fields) < 3:
                continue
            _, bopomofo, pinyin = fields[:3]
            unit = units.get('f:' + pinyin.rstrip('12345').replace('ü','v'))
            if unit:
                self.phones[bopomofo.translate(TONE_STRIP)] = unit
        self.tone_stride = vocab['ml']['tone_stride']
        self.spell = {}
        for reading in vocabulary:
            allowed = candidates[reading]
            self.spell[reading] = np.array([self.chars[c] for c in sorted(allowed) if c in self.chars], dtype=np.int64)

    def encode(self, value):
        return self.tokens.encode(value, add_special_tokens=False).ids

    def units(self, readings):
        result = []
        for reading in readings:
            base = reading.translate(TONE_STRIP)
            token = self.phones.get(base)
            if not token:
                return None
            tones = [tone for symbol,tone in TONES.items() if symbol in reading]
            if len(tones) > 1:
                return None
            tone = tones[0] if tones else 1
            result.append(token + tone * self.tone_stride)
        return result

    @lru_cache(maxsize=24)
    def encode_context(self, prefix):
        # ONNX 編碼器只依賴已提交的左文，可供不同注音片段重用。
        block = [2, *self.tag, *self.encode(self.prefix + prefix), 1]
        tail = np.array([[block[-3], block[-2]]], np.int64)
        cache = self.graph.run(['present_0','present_1','present_2','present_3'],
                               {'input_ids': np.array([block], np.int64),
                                'unit_ids': np.zeros((1, len(block)), np.int64), 'ctx_tail': tail})
        previous = dict(zip(('past_enc_k','past_enc_v','past_choice_k','past_choice_v'), cache))
        return {'past_mask': np.ones((1, len(block)), bool), 'ctx_tail': tail, **previous}

    def score(self, prefix, readings):
        units = self.units(readings)
        allowed = [self.spell.get(reading, ()) for reading in readings]
        if not units or any(not len(a) for a in allowed):
            return None
        feed = {'input_ids':np.array([[4]*len(units)+[1]],np.int64),
                'unit_ids':np.array([units+[0]],np.int64),
                'slot_pos':np.arange(len(units), dtype=np.int64)[None,:],
                'marker_pos':np.empty((1,0), np.int64), **self.encode_context(prefix[-64:])}
        logits, = self.graph.run(['char_logits'], feed)
        posterior = []
        for row, choices in zip(logits[0], allowed):
            values = row[choices].astype(np.float64)
            peak = np.max(values)
            normalized = values - peak - np.log(np.exp(values - peak).sum())
            posterior.append({self.characters[i]:float(v) for i,v in zip(choices,normalized)})
        return posterior


class Sloth:
    def __init__(self, assets, candidates):
        variant = assets / 'sloth-25m'
        onnx = assets / 'sloth-onnx'
        self.readings = json.loads((variant / 'syl_vocab.json').read_text())
        self.tokenizer = Tokenizer.from_file(str(onnx / 'tokenizer/tokenizer.json'))
        size = self.tokenizer.get_vocab_size()
        self.characters = [self.tokenizer.id_to_token(i) for i in range(size)]
        with np.load(variant / 'syl2legal.npz', allow_pickle=False) as legal:
            if legal['mask'].shape != (len(self.readings), size):
                raise ValueError('注音與漢字詞表尺寸不符')
        if self.readings != json.loads((onnx / 'syl_vocab.json').read_text()):
            raise ValueError('兩個注音模型的音節表不一致')
        self.allowed = self.project_candidates(candidates)
        path = onnx / 'onnx/model_quantized.onnx'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        if {row.name for row in self.model.get_inputs()} != {'syl', 'amask', 'hints'}:
            raise ValueError('Sloth ONNX 模型輸入不符')

    def project_candidates(self, table):
        value = {}
        for phone in self.readings:
            ids = {self.tokenizer.token_to_id(text) for text in table.get(phone, ())}
            if ids - {None}:
                value[phone] = np.array(sorted(ids - {None}), dtype=np.int32)
        return value


    def onnx(self, keys, mask, hints):
        return self.model.run(['logits'], {'syl': keys, 'amask': mask, 'hints': hints})[0]


    def score_many(self, samples, batch_size):
        result = [None] * len(samples)
        jobs = []
        for i, (readings, previous) in enumerate(samples):
            if not all(reading in self.allowed for reading in readings):
                continue
            prefix = [self.tokenizer.token_to_id(char) for char in previous[-12:]]
            prefix = [index + 1 for index in prefix if index is not None]
            jobs.append((len(readings) + len(prefix), i, prefix, readings))
        jobs.sort(key=lambda item: item[0])
        for offset in range(0, len(jobs), batch_size):
            batch = jobs[offset:offset + batch_size]
            width = batch[-1][0]
            keys = np.zeros((len(batch), width), dtype=np.int64)
            hints = np.zeros_like(keys)
            mask = np.zeros_like(keys, dtype=bool)
            for index, (length, _, prefix, readings) in enumerate(batch):
                count = len(prefix)
                keys[index, count:length] = [self.readings[phone] for phone in readings]
                hints[index, :count] = prefix
                mask[index, :length] = True
            logits = self.onnx(keys, mask, hints)
            for index, (length, i, prefix, readings) in enumerate(batch):
                posterior = []
                for row, phone in zip(logits[index, len(prefix):length], readings):
                    allowed = self.allowed[phone]
                    values = row[allowed].astype(np.float64)
                    normalized = values - values.max()
                    normalized -= np.log(np.exp(normalized).sum())
                    posterior.append({self.characters[j]: float(v) for j, v in zip(allowed, normalized)})
                result[i] = posterior
        return result


def combine_posteriors(left, right):
    if not left or not right:
        return left or right
    if len(left) != len(right):
        raise ValueError('兩個注音模型的音節數不一致')
    combined = []
    for a, b in zip(left, right):
        words = sorted(a.keys() | b.keys())
        scores = np.logaddexp([a.get(word, -math.inf) for word in words],
                              [b.get(word, -math.inf) for word in words]) - math.log(2)
        combined.append(dict(zip(words, scores.tolist())))
    return combined


class ConsensusPronunciation:
    def __init__(self, assets, dictionary):
        vocabulary = json.loads((assets / 'phonetic-training.json').read_text())
        project = np.load(assets / 'phonetic-candidates.npy', allow_pickle=False)
        chars = vocabulary['characters']
        readings = vocabulary['readings']
        candidates = {reading: {chars[i] for i in indices if i} for reading, indices in zip(readings, project)}
        for reading, words in dictionary.items():
            for word in words:
                if len(word) == 1:
                    candidates.setdefault(reading, set()).add(word)
        self.sloth = Sloth(assets, candidates)
        self.pumpkin = Pumpkin(assets, readings, candidates)
        self.max_slots = self.pumpkin.max_slots
        self.consensus = None

    def score(self, left, readings):
        sloth, = self.sloth.score_many([(readings, left)], 1)
        pumpkin = self.pumpkin.score(left, readings)
        self.sources = sloth, pumpkin
        self.consensus = None
        if sloth and pumpkin:
            first = [max(row, key=row.get) for row in sloth]
            second = [max(row, key=row.get) for row in pumpkin]
            if first == second and all(min(a.get(ch, -math.inf), b.get(ch, -math.inf)) >= math.log(0.5)
                                       for a, b, ch in zip(sloth, pumpkin, first)):
                self.consensus = ''.join(first)
        return combine_posteriors(sloth, pumpkin)
