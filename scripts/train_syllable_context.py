#!/usr/bin/env python3
"""訓練讀音語境模型。三個步驟依序為 data、train、pack，只讀取本機已下載的語料及權重。

data   把繁中語料切成短列，依既有詞庫標出每個漢字的讀音
train  由中文 BERT 起步，學習在已知讀音下選出正確的字
pack   量化為 worker 使用的格式，並寫入來源與摘要
"""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import accumulate
import json
import math
import multiprocessing
from pathlib import Path
from random import Random
import re
import shutil
import subprocess
import sys
import time
from zlib import crc32

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / 'src/unifyIME/Resources'
sys.path.insert(0, str(ROOT / 'src/unifyIME/CommitModel/worker'))
from lattice import Lexicon  # noqa: E402

HAN = re.compile(r'[\u3400-\u9fff]')
PASSAGE = re.compile(r'[\u3400-\u9fff，。！？；：、（）「」『』《》…0-9A-Za-z ]+')
# 出現這些字的段落多半由簡體自動轉換而來，字形不可靠。
CONVERTED = set('爲裏纔迴麽衆啓牀綫羣峯産説囯嚮齣傢錶韆闆鬍鬚麯')
SYLLABLE = re.compile('(?=.)[ㄅ-ㄙ]?[ㄧㄨㄩ]?[ㄚ-ㄦ]?[ˊˇˋ˙]?')
WIDTH = 62
OVERLAP = 14
LEFT = 24
UNKNOWN, CLS, SEP, MASK = 100, 101, 102, 103


def digest(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def load_vocabulary(path):
    return {token: i for i, token in enumerate(path.read_text().rstrip('\n').split('\n'))}


def annotations(singles):
    """傳回每個詞的（累計機率, 逐字讀音）。多個讀音都有詞頻時，依詞頻比例使用。"""
    readings = defaultdict(dict)
    for name in ('phrase_map', 'common_map'):
        for line in (RESOURCES / f'{name}.tsv').read_text().splitlines():
            reading, word, *weight = line.split('\t')
            if 1 <= len(word) <= 8 and all(map(HAN.fullmatch, word)):
                readings[word].setdefault(reading, float(weight[0]) if weight else 0.0)
    sounds = defaultdict(set)
    for reading, words in singles.items():
        for word in words:
            sounds[word].add(reading)

    def split(reading, word):
        # 輕聲等詞內變讀不一定列在單字表，先依注音結構拆音節。
        syllables = SYLLABLE.findall(reading)
        if len(syllables) == len(word):
            return tuple(syllables)
        paths = {0: ()}
        for char in word:
            paths = {start + len(sound): prefix + (sound,) for start, prefix in paths.items()
                     for sound in sorted(sounds[char], reverse=True) if reading.startswith(sound, start)}
        return paths.get(len(reading))

    result, usage = {}, defaultdict(Counter)
    for word, options in readings.items():
        if len(word) == 1:
            continue
        paths = {path: weight for reading, weight in options.items()
                 if weight >= 2 and (path := split(reading, word))}
        for path, weight in paths.items():
            for char, sound in zip(word, path):
                usage[char][sound] += weight
        if paths:
            result[word] = cumulative(paths)
    # 單字沒有自己的詞頻。以它在各詞中的讀音比例推估，並保留少量機會給其他字典音。
    for char, listed in sounds.items():
        total = sum(usage[char][sound] for sound in listed)
        result[char] = cumulative({(sound,): (0.85 * usage[char][sound] / total if total else 0) + 0.15 / len(listed)
                                   for sound in sorted(listed)})
    return result


def cumulative(weights):
    total = sum(weights.values())
    return list(zip(accumulate(weight / total for weight in weights.values()), weights))


class Annotator:
    def __init__(self, vocabulary, readings, excluded):
        self.vocabulary = vocabulary
        self.readings = {reading: i for i, reading in enumerate(readings)}
        self.words = annotations(Lexicon(RESOURCES).singles)
        self.longest = max(map(len, self.words))
        self.excluded = excluded

    def tag(self, text, random):
        """以最長詞優先標出讀音。查不到讀音的字和標點都記為 0。"""
        result = [0] * len(text)
        start = 0
        while start < len(text):
            end = next((end for end in range(min(len(text), start + self.longest), start, -1)
                        if text[start:end] in self.words), start)
            if end > start:
                options = self.words[text[start:end]]
                chance = random.random() if len(options) > 1 else 0
                path = next((path for limit, path in options if chance <= limit), options[-1][1])
                result[start:end] = [self.readings.get(sound, 0) for sound in path]
            start = max(end, start + 1)
        return result

    def rows(self, line):
        text = json.loads(line)['text']
        letters = ''.join(HAN.findall(text))
        if any(letters[i:i+10] in self.excluded for i in range(len(letters) - 9)):
            return None
        random = Random(crc32(text.encode()))
        result = []
        for passage in PASSAGE.findall(text):
            count = len(HAN.findall(passage))
            if count < 4 or count / len(passage) < 0.6 or set(passage) & CONVERTED:
                continue
            tokens = [self.vocabulary.get(char.lower(), UNKNOWN) for char in passage]
            sounds = self.tag(passage, random)
            for start in range(0, len(tokens), WIDTH - OVERLAP):
                part = sounds[start:start+WIDTH]
                if sum(map(bool, part)) >= 4:
                    result.append((tokens[start:start+WIDTH], part, OVERLAP if start else 0))
                if start + WIDTH >= len(tokens):
                    break
        return result


def annotate(line):
    return annotator.rows(line)


def build(args):
    """驗證文章與任一篇訓練文件有連續十字相同時，整篇文件不列入訓練。"""
    global annotator
    excluded = set()
    for path in args.exclude:
        for line in path.read_text().splitlines():
            letters = ''.join(HAN.findall(json.loads(line)['text']))
            excluded.update(letters[i:i+10] for i in range(max(1, len(letters) - 9)))
    annotator = Annotator(load_vocabulary(args.vocabulary), json.loads(args.readings.read_text()), excluded)
    rows, dropped = [], 0
    with (subprocess.Popen(['zstd', '-dc', args.corpus], stdout=subprocess.PIPE) as source,
          multiprocessing.get_context('fork').Pool(args.jobs) as pool):
        for found in pool.imap(annotate, source.stdout, chunksize=32):
            if found is None:
                dropped += 1
            else:
                rows.extend(found)
    if source.returncode:
        raise ValueError('語料無法解壓縮')
    tokens, sounds = np.zeros((2, len(rows), WIDTH), dtype=np.uint16)
    for i, (row, part, _) in enumerate(rows):
        tokens[i, :len(row)], sounds[i, :len(part)] = row, part
    record = {'corpus': args.corpus.name, 'sha256': digest(args.corpus), 'rows': len(rows),
              'syllables': int((sounds > 0).sum()), 'excluded_documents': dropped}
    np.savez(args.output, tokens=tokens, readings=sounds, left=np.array([row[2] for row in rows], dtype=np.uint8),
             record=json.dumps(record))
    print(json.dumps(record))


class Batches:
    """一半的列整句遮住，其餘部分遮住並混入同音錯字。"""

    def __init__(self, shards, choices, tokens_per_batch, seed):
        self.tokens = np.concatenate([shard['tokens'] for shard in shards])
        self.readings = np.concatenate([shard['readings'] for shard in shards])
        self.left = np.concatenate([shard['left'] for shard in shards])
        self.lengths = (self.tokens > 0).sum(1)
        self.size = tokens_per_batch
        self.random = np.random.default_rng(seed)
        self.count = len(choices)
        self.width = max(map(len, choices))
        self.choices = np.zeros((self.count, self.width), dtype=np.int32)
        self.noise = np.zeros((self.count, self.width))
        self.legal = np.zeros((self.count, self.tokens.max() + 1), dtype=bool)
        frequency = np.bincount(self.tokens.reshape(-1), minlength=self.legal.shape[1]) + 1.0
        for i, row in enumerate(choices):
            self.choices[i, :len(row)] = row
            row = [token for token in row if token < self.legal.shape[1]]
            self.legal[i, row] = True
            if row:
                chances = np.cumsum(frequency[row] ** 0.5)
                self.noise[i, :len(row)] = chances / chances[-1]
                self.noise[i, len(row):] = 2

    def __iter__(self):
        while True:
            order = self.random.permutation(len(self.tokens))
            for start in range(0, len(order), 100_000):
                tokens, sounds = self.crop(order[start:start+100_000])
                lengths = (tokens > 0).sum(1)
                part = np.argsort(lengths, kind='stable')
                part = part[lengths[part] >= 4]
                groups, i = [], 0
                while i < len(part):
                    width = self.round(lengths[part[min(i + 600, len(part) - 1)]])
                    size = max(8, self.size // (width + 2))
                    groups.append(part[i:i+size])
                    i += size
                for j in self.random.permutation(len(groups)):
                    if len(groups[j]) >= 8:
                        width = self.round(lengths[groups[j]].max())
                        yield self.make(tokens[groups[j], :width], sounds[groups[j], :width])

    @staticmethod
    def round(width):
        return min(WIDTH, (int(width) + 7) // 8 * 8)

    def pick(self, allowed):
        """每列隨機選一個允許的位置，沒有時傳回 -1。"""
        chosen = (self.random.random(allowed.shape) * allowed).argmax(1)
        return np.where(allowed.any(1), chosen, -1)

    def crop(self, rows):
        """每列截出左文和一個子句，並去掉過長的左文。多數子句的起訖都在標點處，和送字時相同。"""
        random, count = self.random.random, len(rows)
        tokens = np.pad(self.tokens[rows].astype(np.int32), ((0, 0), (0, 1)))
        sounds = np.pad(self.readings[rows].astype(np.int32), ((0, 0), (0, 1)))
        lengths, columns = self.lengths[rows], np.arange(WIDTH + 1)[None]
        gaps = (sounds == 0) & (columns < lengths[:, None])
        first = self.left[rows].astype(int)
        after = np.pad(gaps[:, :-1], ((0, 0), (1, 0))) & (columns >= first[:, None]) & (columns <= lengths[:, None] * 0.7)
        aligned, kind = self.pick(after), random(count)
        anywhere = np.maximum(first, (random(count) * np.minimum(26, lengths * 0.5)).astype(int))
        start = np.where(kind < 0.55, np.where(aligned >= 0, aligned, first), np.where(kind < 0.75, anywhere, first))
        aligned, kind = self.pick(gaps & (columns >= start[:, None] + 3)), random(count)
        anywhere = np.minimum(lengths, start + 4 + (random(count) * 24).astype(int))
        end = np.where(kind < 0.6, np.where(aligned >= 0, aligned, lengths), np.where(kind < 0.75, anywhere, lengths))
        shift = np.maximum(0, start - LEFT)[:, None] + columns[:, :WIDTH]
        inside = shift < end[:, None]
        shift = np.minimum(shift, WIDTH)
        tokens = np.where(inside, np.take_along_axis(tokens, shift, axis=1), 0)
        sounds = np.where(inside & (shift >= start[:, None]), np.take_along_axis(sounds, shift, axis=1), 0)
        return tokens, np.where(self.legal[sounds, tokens], sounds, 0)

    def make(self, tokens, sounds):
        random, (count, width) = self.random.random, tokens.shape
        spoken = sounds > 0
        full = random(count) < 0.5
        masked = (random(tokens.shape) < np.where(full, 1, 0.1 + 0.5 * random(count))[:, None]) & spoken
        noisy = (random(tokens.shape) < np.where(full, 0, 0.25 * random(count))[:, None]) & spoken & ~masked
        shown = np.where(masked, MASK, tokens)
        picked = sounds[noisy]
        index = (self.noise[picked] < random(len(picked))[:, None]).sum(1)
        shown[noisy] = self.choices[picked, np.minimum(index, self.width - 1)]
        weights = np.where(masked | noisy, 1.0, np.where(spoken, 0.15, 0))
        ids = np.zeros((count, width + 2), dtype=np.int32)
        ids[:, 0], ids[:, 1:-1] = CLS, shown
        ids[np.arange(count), (tokens > 0).sum(1) + 1] = SEP
        inputs = np.zeros_like(ids)
        inputs[:, 1:-1] = np.where(spoken & ~masked, sounds + self.count, sounds)
        selected = np.flatnonzero(weights)
        padding = -len(selected) % 128
        flat = np.pad(selected, (0, padding))
        row, column = np.divmod(flat, width)
        return (ids, inputs, (row * (width + 2) + column + 1).astype(np.int32), sounds.reshape(-1)[flat],
                tokens.reshape(-1)[flat], np.pad(weights.reshape(-1)[selected], (0, padding)).astype(np.float32))


def initial_weights(path, choices, frequency):
    """還原量化後的中文 BERT。讀音向量從同讀音各字的加權平均起步。"""
    import mlx.core as mx
    packed, meta = mx.load(str(path), return_metadata=True)
    options = dict(bits=int(meta['bits']), group_size=int(meta['group']))
    weights = {}
    for name, value in packed.items():
        base, _, kind = name.rpartition('.')
        if kind == 'w':
            weights[name] = mx.dequantize(value, packed[base+'.s'], packed[base+'.z'], **options)
        elif kind not in ('s', 'z'):
            weights[name] = value
    weights['positions'] = weights['positions'][:128]
    words = np.array(weights['words.w'].astype(mx.float32))
    sounds = np.zeros((2 * len(choices), words.shape[1]), dtype=np.float32)
    for i, row in enumerate(choices):
        if row:
            sounds[i] = frequency[row] @ words[row] / frequency[row].sum()
    weights['readings'] = mx.array(sounds)
    return {name: value.astype(mx.float32) for name, value in weights.items()}


def forward(weights, ids, readings, positions):
    import mlx.core as mx
    from mlx.nn import gelu

    def get(name):
        return weights[name].astype(mx.bfloat16)

    def linear(name, x):
        return x @ get(name+'.w').T + get(name+'.b')

    def norm(name, x):
        return mx.fast.layer_norm(x, get(name+'.g'), get(name+'.b'), 1e-12)

    batch, width = ids.shape
    sounds = get('readings')[readings] * (readings > 0)[..., None]
    x = norm('embed', get('words.w')[ids] + get('positions')[:width] + sounds)
    mask = (ids != 0)[:, None, None, :]
    for layer in range(12):
        name = f'{layer}.'
        qkv = linear(name+'qkv', x).reshape(batch, width, 3, 12, 64)
        q, k, v = [part.squeeze(2).transpose(0, 2, 1, 3) for part in mx.split(qkv, 3, axis=2)]
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
        x = norm(name+'attn_norm', x + linear(name+'attn', attn.transpose(0, 2, 1, 3).reshape(batch, width, 768)))
        x = norm(name+'out_norm', x + linear(name+'out', gelu(linear(name+'ff', x))))
    x = norm('mlm_norm', gelu(linear('mlm', x.reshape(-1, 768)[positions])))
    return linear('words', x)


def train(args):
    import mlx.core as mx
    import mlx.optimizers as optimizers

    readings = json.loads(args.readings.read_text())
    vocabulary = load_vocabulary(args.vocabulary)
    singles = Lexicon(RESOURCES).singles
    choices = [sorted(vocabulary[word] for word in singles.get(reading, ()) if word in vocabulary)
               for reading in readings]
    shards = [np.load(path) for path in args.data]
    batches = Batches(shards, choices, args.tokens, args.seed)
    if args.resume:
        weights = mx.load(str(args.resume))
    else:
        frequency = np.bincount(batches.tokens.reshape(-1), minlength=len(vocabulary)) + 1.0
        weights = initial_weights(args.base, choices, frequency)
    table = mx.array(batches.choices)

    def loss(weights, ids, sounds, positions, reading, target, weight):
        legal = table[reading]
        scores = mx.take_along_axis(forward(weights, ids, sounds, positions), legal, axis=1).astype(mx.float32)
        scores = mx.where(legal > 0, scores, -1e9)
        # 只在這個讀音的合法字之間比較。
        chances = scores - mx.logsumexp(scores, axis=1, keepdims=True)
        return -(mx.where(legal == target[:, None], chances, 0).sum(1) * weight).sum() / weight.sum()

    def rate(step):
        decay = mx.cos(mx.minimum(1.0, step / args.steps) * math.pi / 2)
        return args.rate * mx.minimum((step + 1) / 200, mx.maximum(0.02, decay))

    optimizer = optimizers.AdamW(rate, weight_decay=0.01)
    state = [weights, optimizer.state]

    def step(*batch):
        value, gradients = mx.value_and_grad(loss)(weights, *batch)
        gradients, _ = optimizers.clip_grad_norm(gradients, 1.0)
        weights.update(optimizer.apply_gradients(gradients, weights))
        return value

    step = mx.compile(step, inputs=state, outputs=state)
    mx.set_cache_limit(2 << 30)
    started, recent = time.monotonic(), []
    for number, batch in zip(range(1, args.steps + 1), batches):
        value = step(*map(mx.array, batch))
        mx.eval(value, state)
        recent.append(value.item())
        if number % 100 == 0:
            print(f'{number} 損失 {np.mean(recent):.4f}，{time.monotonic() - started:.0f} 秒', flush=True)
            recent.clear()
        if number % 500 == 0 or number == args.steps:
            mx.save_safetensors(str(args.output), weights)


def pack(args):
    import mlx.core as mx
    args.output.mkdir(parents=True, exist_ok=False)
    packed = {}
    # 同一條訓練路徑上的數份權重取平均，比單獨任何一份準確。
    sources = [mx.load(str(path)) for path in args.weights]
    for name in sources[0]:
        value = (sum(source[name].astype(mx.float32) for source in sources) / len(sources)).astype(mx.float16)
        if name == 'readings' or name.endswith('.w'):
            base = name.removesuffix('.w')
            packed.update(zip((base+'.w', base+'.s', base+'.z'), mx.quantize(value, group_size=64, bits=args.bits)))
        else:
            packed[name] = value
    mx.save_safetensors(str(args.output / 'model.safetensors'), packed,
                        metadata={'bits': str(args.bits), 'group': '64'})
    shutil.copyfile(args.readings, args.output / 'readings.json')
    shutil.copyfile(args.vocabulary, args.output / 'vocab.txt')
    record = {
        'format': 1,
        'base': 'https://huggingface.co/google-bert/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea',
        'license': 'Apache-2.0',
        'data': 'https://huggingface.co/datasets/agentlans/traditional-chinese',
        'data_license': 'ODC Attribution 1.0',
        'shards': [json.loads(str(np.load(path)['record'])) for path in args.data],
        'bits': args.bits, 'group_size': 64,
        'files': {name: digest(args.output / name) for name in ('model.safetensors', 'readings.json', 'vocab.txt')},
    }
    (args.output / 'metadata.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'NOTICE.txt').write_text(
        'Google BERT Base Chinese，Google，Apache License 2.0。\n' + record['base'] + '\n'
        '變更：合併注意力矩陣，加入每個音節的讀音向量，以繁體中文語料微調為讀音選字模型，並量化為 '
        f'{args.bits} 位元。\n授權全文見模型包 qwen35-tw-ime-08-raw/LICENSE。\n\n'
        '訓練資料：agentlans/traditional-chinese，ODC Attribution License 1.0。\n' + record['data'] + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument('--vocabulary', type=Path, required=True, help='中文 BERT 的 vocab.txt')
    shared.add_argument('--readings', type=Path, required=True, help='讀音編號表，第一項保留給沒有讀音的位置')
    command = commands.add_parser('data', parents=[shared])
    command.add_argument('corpus', type=Path, help='每行一篇文件的 .jsonl.zst')
    command.add_argument('output', type=Path)
    command.add_argument('--exclude', type=Path, nargs='*', default=[], help='驗證文章，每行含 text 的 JSONL')
    command.add_argument('--jobs', type=int, default=4)
    command.set_defaults(run=build)
    command = commands.add_parser('train', parents=[shared])
    command.add_argument('base', type=Path, help='quantize_commit_model_context.py 產生的中文 BERT')
    command.add_argument('output', type=Path, help='浮點權重 safetensors')
    command.add_argument('--data', type=Path, nargs='+', required=True)
    command.add_argument('--steps', type=int, default=7000)
    command.add_argument('--tokens', type=int, default=6144, help='每批的總 token 數')
    command.add_argument('--rate', type=float, default=1e-4)
    command.add_argument('--seed', type=int, default=1)
    command.add_argument('--resume', type=Path)
    command.set_defaults(run=train)
    command = commands.add_parser('pack', parents=[shared])
    command.add_argument('weights', type=Path, nargs='+', help='浮點權重。多份時取平均')
    command.add_argument('output', type=Path, help='新的 syllable-context 目錄')
    command.add_argument('--data', type=Path, nargs='+', required=True)
    command.add_argument('--bits', type=int, choices=(4, 8), default=4)
    command.set_defaults(run=pack)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
