#!/usr/bin/env python3
"""把固定版本的中文遮罩語言模型轉為 MLX 量化權重。只讀取本機已下載的資料。"""
import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path

import mlx.core as mx

REVISION = '8f23c25b06e129b6c986331a13d8d025a92cf0ea'
DIGEST = '3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3'
VOCAB = '45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c'


def digest(path):
    with path.open('rb') as contents:
        return file_digest(contents, 'sha256').hexdigest()


def convert(source, output, bits, group=64):
    raw = mx.load(source)
    packed = {}

    def quantize(name, weight):
        vals = mx.quantize(weight.astype(mx.float16), group_size=group, bits=bits)
        for ext, val in zip(('.w','.s','.z'), vals):
            packed[name+ext] = val

    def norm(name, parent):
        packed[name+'.g'] = raw[parent+'.LayerNorm.gamma'].astype(mx.float16)
        packed[name+'.b'] = raw[parent+'.LayerNorm.beta'].astype(mx.float16)

    def linear(name, *parents):
        quantize(name, mx.concatenate([raw[p+'.weight'] for p in parents]))
        packed[name+'.b'] = mx.concatenate([raw[p+'.bias'] for p in parents]).astype(mx.float16)

    emb = 'bert.embeddings'
    norm('embed', emb)
    quantize('words', raw[emb+'.word_embeddings.weight'])
    packed['positions'] = (raw[emb+'.position_embeddings.weight'] + raw[emb+'.token_type_embeddings.weight'][0]).astype(mx.float16)
    for layer in range(12):
        src, dst = f'bert.encoder.layer.{layer}.', f'{layer}.'
        linear(dst+'qkv', *(src+'attention.self.'+part for part in ('query','key','value')))
        linear(dst+'attn', src+'attention.output.dense')
        norm(dst+'attn_norm', src+'attention.output')
        linear(dst+'ff', src+'intermediate.dense')
        linear(dst+'out', src+'output.dense')
        norm(dst+'out_norm', src+'output')
    linear('mlm','cls.predictions.transform.dense')
    norm('mlm_norm','cls.predictions.transform')
    packed['words.b'] = raw['cls.predictions.bias'].astype(mx.float16)
    mx.save_safetensors(output, packed, metadata={'bits':str(bits),'group':str(group)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='固定版本的 model.safetensors 及 vocab.txt 所在目錄')
    parser.add_argument('destination', type=Path, help='輸出至新目錄，保留原始權重')
    parser.add_argument('--bits', type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    source = args.source / 'model.safetensors'
    if digest(source) != DIGEST or digest(args.source / 'vocab.txt') != VOCAB:
        parser.error('來源模型或詞表摘要不符')
    args.destination.mkdir(parents=True, exist_ok=False)
    target = args.destination / 'model.safetensors'
    mx.set_cache_limit(64 << 20)
    convert(source, target, args.bits)
    metadata = {
        'source': 'https://huggingface.co/google-bert/bert-base-chinese/tree/' + REVISION,
        'license': 'Apache-2.0',
        'original_sha256': DIGEST, 'converted_sha256': digest(target), 'vocab_sha256': VOCAB,
        'original_bytes': source.stat().st_size, 'converted_bytes': target.stat().st_size,
        'mlx': version('mlx'), 'group_size': 64, 'bits': args.bits
    }
    (args.destination / 'quantization.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (args.destination / 'NOTICE.txt').write_text(
        'Google BERT Base Chinese，Google，Apache License 2.0。\n' + metadata['source'] +
        f"\n本機選字版合併注意力矩陣並量化為 {args.bits} 位元。授權全文見模型包 qwen35-tw-ime-08-raw/LICENSE。\n")
    print(f"量化完成 {metadata['original_bytes']:,} → {metadata['converted_bytes']:,} 位元組")


if __name__ == '__main__':
    main()
