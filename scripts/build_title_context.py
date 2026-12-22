#!/usr/bin/env python3
"""由本機中文維基百科條目標題及既有單字讀音建立離線專名索引。"""
import argparse
from collections import defaultdict
import gzip
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

SOURCE = 'https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-all-titles-in-ns0.gz'
SOURCE_SHA256 = '45f1c5554ee48f058f9be45b9b18bfd0cb574c32edc8b4750292ffc15e2fe294'
UNIHAN_SHA256 = '3f23cd71872633f3350875d25bd388e83b60fa71807634c9a600ec26f38a68ab'
NORMALIZED_SHA256 = '767a7cf92029b91d929646007b3924c2da87777e46b9b6242a50ce883ec33159'
MAGIC = b'UTITLE01'
BUCKETS = 1 << 19
TONES = 'ˇˋˊ˙'
HAN = re.compile(r'[\u3400-\u9fff]{2,12}')
NOTICE = f"""中文維基百科標題索引
來源為中文維基百科貢獻者撰寫的條目標題，取自 Wikimedia 公開資料庫。
{SOURCE}
條目與編輯歷史可從 https://zh.wikipedia.org/ 查閱。
本索引移除括號分類及間隔號，轉為繁體，去除重複名稱，
並依既有詞庫涵蓋的單字讀音整理為三至十二字的查詢索引。
本標題資料與改作依 CC BY-SA 4.0（姓名標示－相同方式分享）提供。
https://creativecommons.org/licenses/by-sa/4.0/
https://dumps.wikimedia.org/legal.html
"""


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def read_phones(resources):
    phones = defaultdict(set)
    for name in ('common_map.tsv', 'phrase_map.tsv'):
        with (resources / name).open(encoding='utf-8') as stream:
            for line in stream:
                fields = line.rstrip('\n').split('\t')
                if len(fields) >= 2 and len(fields[1]) == 1 and '\u3400' <= fields[1] <= '\u9fff':
                    phones[fields[1]].add(fields[0].rstrip(TONES))
    return dict(phones)


def normalized_titles(source, variants, uconv, temp, metadata):
    # 原字不是簡體專用字時也保留原標題，避免繁轉繁時丟掉既有字形。
    simplified = set()
    for line in variants.read_text(encoding='utf-8').splitlines():
        fields = line.split('\t')
        if len(fields) == 3 and fields[1] == 'kTraditionalVariant' and fields[0] not in fields[2].split():
            simplified.add(chr(int(fields[0][2:], 16)))
    original, merged, sorted_titles = temp / 'original', temp / 'merged', temp / 'titles'
    count = 0
    with gzip.open(source, 'rt', encoding='utf-8') as lines, original.open('w', encoding='utf-8') as out, \
            merged.open('w', encoding='utf-8') as kept:
        if next(lines, '').rstrip() != 'page_title':
            raise ValueError('中文維基百科標題檔缺少 page_title 表頭')
        for line in lines:
            count += 1
            word = line.split('_(', 1)[0].split('（', 1)[0].rstrip().replace('·', '')
            if HAN.fullmatch(word):
                out.write(word + '\n')
                if not simplified.intersection(word):
                    kept.write(word + '\n')
    metadata['source_titles'] = count
    metadata['uconv'] = subprocess.check_output([uconv, '-V'], text=True).strip()
    with merged.open('ab') as out:
        subprocess.run([uconv, '-f', 'utf-8', '-t', 'utf-8', '-x', 'Simplified-Traditional', original],
                       stdout=out, check=True)
    with sorted_titles.open('wb') as out:
        subprocess.run(['sort', '-u', '-T', temp, merged], stdout=out, check=True,
                       env={**os.environ, 'LC_ALL': 'C'})
    if digest(sorted_titles) != NORMALIZED_SHA256:
        raise ValueError('轉換後的標題摘要不同，請核對 ICU 版本及來源')
    metadata['normalized_sha256'] = NORMALIZED_SHA256
    return sorted_titles


def write_index(titles, phones, dest):
    buckets = [bytearray() for _ in range(BUCKETS)]
    entries = names = 0
    with titles.open(encoding='utf-8') as stream:
        for line in stream:
            word = line.rstrip('\n')
            if not 3 <= len(word) <= 12 or not all(c in phones for c in word):
                continue
            # 前三音節去調後查桶。實際選字時須重新比對全詞的每個含調音節。
            prefix = product(phones[word[0]], phones[word[1]], phones[word[2]])
            keys = {zlib.crc32(' '.join(p).encode('utf-8')) & (BUCKETS - 1) for p in prefix}
            record = bytes([len(word)]) + word.encode('utf-16-le')
            for key in keys:
                buckets[key].extend(record)
            names += 1
            entries += len(keys)
    offsets = bytearray(4 * (BUCKETS + 1))
    total = 0
    for i, bucket in enumerate(buckets, 1):
        total += len(bucket)
        struct.pack_into('<I', offsets, 4 * i, total)
    with dest.open('xb') as out:
        out.write(struct.pack('<8sII', MAGIC, BUCKETS, entries))
        out.write(offsets)
        out.writelines(buckets)
    return dict(names=names, entries=entries, buckets=BUCKETS, bytes=dest.stat().st_size, sha256=digest(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='已下載的 zhwiki-latest-all-titles-in-ns0.gz')
    parser.add_argument('destination', type=Path, help='建立新的專名索引目錄')
    parser.add_argument('--resources', type=Path, default=Path(__file__).resolve().parents[1] / 'src/unifyIME/Resources',
                        help='含 common_map.tsv 與 phrase_map.tsv 的資料夾')
    parser.add_argument('--variants', required=True, type=Path, help='既有模型的 Unihan_Variants.txt')
    parser.add_argument('--uconv', default='uconv', help='ICU 79.1 的 uconv 執行檔')
    args = parser.parse_args()
    if digest(args.source) != SOURCE_SHA256 or digest(args.variants) != UNIHAN_SHA256:
        parser.error('來源標題或 Unihan 異體字表摘要不符')
    if args.destination.exists():
        parser.error('請指定未使用的輸出目錄')
    meta = dict(source=SOURCE, source_sha256=SOURCE_SHA256, license='CC BY-SA 4.0', unihan_sha256=UNIHAN_SHA256,
                lexicons={n: digest(args.resources / n) for n in ('common_map.tsv', 'phrase_map.tsv')})
    phones = read_phones(args.resources)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.destination.parent, prefix='.titles-') as directory:
        temp = Path(directory)
        titles = normalized_titles(args.source, args.variants, args.uconv, temp, meta)
        ready = temp / 'output'
        ready.mkdir()
        meta.update(write_index(titles, phones, ready / 'titles.bin'))
        (ready / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        (ready / 'NOTICE.txt').write_text(NOTICE, encoding='utf-8')
        ready.rename(args.destination)
    print(f"已建立 {meta['names']:,} 個名稱、{meta['entries']:,} 筆索引，共 {meta['bytes']:,} 位元組")


if __name__ == '__main__':
    main()
