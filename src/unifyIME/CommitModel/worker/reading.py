"""以讀音和上下文證據校正合法的繁體字形。"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import BertWordPieceTokenizer

TONE = str.maketrans({'1': '', '2': 'ˊ', '3': 'ˇ', '4': 'ˋ', '5': '˙'})
UNICODE_SHA256 = '3f23cd71872633f3350875d25bd388e83b60fa71807634c9a600ec26f38a68ab'
MAXIMUM_OLD = 0.08
MINIMUM_NEW = 0.90
TONES = 'ˊˇˋ˙'


def read_phones(path):
    return [tuple(line.split('\t')) for line in path.read_text().splitlines()]


class G2PW:
    def __init__(self, root: Path, threads=2):
        model = root/'G2PWModel'
        multi = read_phones(model/'POLYPHONIC_CHARS.txt')
        labels = {phone: idx for idx, phone in enumerate(sorted({phone for _, phone in multi}))}
        by_char = defaultdict(dict)
        for char, phone in multi:
            by_char[char][phone.translate(TONE)] = labels[phone]
        self.labels = dict(by_char)
        self.size = len(labels)
        self.characters = {char: i for i, char in enumerate(sorted(by_char))}
        self.single = {c: phone.translate(TONE) for c, phone in read_phones(model/'MONOPHONIC_CHARS.txt')}
        self.tokenizer = BertWordPieceTokenizer(str(root/'bert-tokenizer'/'vocab.txt'), lowercase=True)
        if self.tokenizer.token_to_id('[CLS]') != 101 or self.tokenizer.token_to_id('[SEP]') != 102:
            raise ValueError('g2pW 的 tokenizer 字表不符')
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model/'g2pw.onnx'), options, providers=['CPUExecutionProvider'])
        names = {item.name: item.type for item in self.session.get_inputs()}
        if names != {'input_ids': 'tensor(int64)', 'token_type_ids': 'tensor(int64)',
                     'attention_mask': 'tensor(int64)', 'phoneme_mask': 'tensor(float)',
                     'char_ids': 'tensor(int64)', 'position_ids': 'tensor(int64)'}:
            raise ValueError('g2pW ONNX 的輸入欄位與固定版本不同')
        if self.session.get_outputs()[0].shape[-1] != self.size:
            raise ValueError('g2pW 讀音標籤與固定模型不同')

    def monophonic(self, char, reading):
        return self.single.get(char) == reading

    def handles(self, char, reading):
        return reading in self.labels.get(char, {})

    @lru_cache(maxsize=256)
    def tokens(self, text):
        return self.tokenizer.encode(text)

    def encode(self, text, position):
        beginning = max(0, position - 16)
        nearby = text[beginning:position + 16]
        local = position - beginning
        data = self.tokens(nearby)
        target = next((i for i, (start, end) in enumerate(data.offsets) if start <= local < end), None)
        if target is None:
            raise ValueError('g2pW tokenizer 未保留指定漢字的位置')
        return data.ids, target

    def probabilities(self, queries, batch_size=24):
        """輸出每個文字位置的候選讀音分布，查詢不包含原文答案。"""
        encoded = [(text, position, *self.encode(text, position)) for text, position in dict.fromkeys(queries)]
        result = {}
        encoded.sort(key=lambda item: len(item[2]))
        for offset in range(0, len(encoded), batch_size):
            group = encoded[offset:offset+batch_size]
            width = len(group[-1][2])
            ids = np.zeros((len(group), width), dtype=np.int64)
            visible = np.zeros_like(ids)
            mask = np.zeros((len(group), self.size), dtype=np.float32)
            character, positions = [], []
            for idx, (text, position, token_ids, token_position) in enumerate(group):
                char = text[position]
                ids[idx, :len(token_ids)] = token_ids
                visible[idx, :len(token_ids)] = 1
                mask[idx, list(self.labels[char].values())] = 1
                character.append(self.characters[char])
                positions.append(token_position)
            probabilities, = self.session.run(None, {'input_ids': ids, 'attention_mask': visible,
                                                      'token_type_ids': np.zeros_like(ids), 'phoneme_mask': mask,
                                                      'char_ids': np.asarray(character, dtype=np.int64),
                                                      'position_ids': np.asarray(positions, dtype=np.int64)})
            for (text, position, _, _), scores in zip(group, probabilities, strict=True):
                result[text, position] = {phone: float(scores[index]) for phone, index in self.labels[text[position]].items()}
        return result


def load_variants(path):
    with path.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest() != UNICODE_SHA256:
            raise ValueError('Unihan 17.0.0 異體表摘要不同')
    traditional, simplified = defaultdict(set), defaultdict(set)
    properties = {'kTraditionalVariant':traditional, 'kSimplifiedVariant':simplified}
    for line in path.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        source, field, related = line.split('\t')
        if field not in properties:
            continue
        char = chr(int(source[2:],16))
        properties[field][char].update(chr(int(point[2:],16)) for point in related.split())
    return {char:tuple(sorted(option for option in choices if option!=char and char in simplified.get(option,())))
            for char,choices in traditional.items()}


def segments(reading):
    return reading.rstrip(TONES)


def probability(distribution, reading):
    return min(1.0, sum(chance for phone,chance in distribution.items() if segments(phone)==segments(reading)))


def differs_in_segment(labels):
    return len({segments(phone) for phone in labels}) > 1


@dataclass(frozen=True)
class Alternative:
    text: str
    position: int
    reading: str
    query: tuple[str, int] | None


class ReadingVariantGuard:
    def __init__(self, weights: Path, variants: Path, dictionary):
        self.model = G2PW(weights)
        self.variants = load_variants(variants)
        self.exact = dictionary

    def plan(self, left, readings, original):
        if len(original) != len(readings):
            return {}
        prefix = left[-16:]
        old_text = prefix + original
        result = {}
        for index, (char, reading) in enumerate(zip(original,readings,strict=True)):
            alternatives = self.variants.get(char)
            exact = self.exact.get(reading,{})
            initial = self.model.labels.get(char,{})
            if not alternatives or reading not in initial or not differs_in_segment(initial):
                continue
            options = []
            for choice in alternatives:
                if choice not in exact:
                    continue
                labels = self.model.labels.get(choice,{})
                if reading not in labels and not self.model.monophonic(choice,reading):
                    continue
                changed = old_text[:len(prefix)+index] + choice + old_text[len(prefix)+index+1:]
                query = (changed,len(prefix)+index) if differs_in_segment(labels) else None
                options.append(Alternative(choice,index,reading,query))
            if options:
                result[old_text,len(prefix)+index] = options
        return result

    def adjust_many(self, samples):
        plans = [self.plan(left,readings,text) for left,readings,text in samples]
        original = self.model.probabilities(query for plan in plans for query in plan)
        supported = [{key:options for key,options in plan.items()
                      if probability(original[key],options[0].reading) <= MAXIMUM_OLD} for plan in plans]
        alternatives = self.model.probabilities(option.query for plan in supported for options in plan.values()
                                                   for option in options if option.query is not None)
        output = []
        for (_,_,text), groups in zip(samples,supported,strict=True):
            chars, changes = list(text), []
            for options in groups.values():
                valid = [option for option in options if option.query is None or
                         probability(alternatives[option.query],option.reading) >= MINIMUM_NEW]
                if len(valid) == 1:
                    option, = valid
                    chars[option.position] = option.text
                    changes.append(option.position)
            output.append((''.join(chars),changes))
        return output

    def adjust(self, left, readings, text):
        (actual, changes), = self.adjust_many([(left,readings,text)])
        return actual,changes
