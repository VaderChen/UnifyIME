"""在本機為正式版提供注音排序與讀音校正。"""
import argparse
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
from mlx_lm.utils import load_model
import numpy as np
from transformers import AutoTokenizer

from language import BoundaryCausal, CachedCausal, PhraseBeam, PROMPT, mlx_conditional_scores
from lattice import CharacterContext, ExistingSpelling, LatticePaths, NativeSpellingProtection, legal_path, lexicon
from phonetics import ConsensusPronunciation
from reading import ReadingVariantGuard

LIGHT_SCORE_MARGIN = 2 * 0.45 * 0.60
RANKING = (0.25, 0.5, True, 1)
PHRASE_BUDGET_SECONDS = 0.65
NATIVE_MARGIN = 0.12
NATIVE_MAXIMUM_SYLLABLES = 5


class CommitRanker:
    def __init__(self, assets, resources):
        dictionary = lexicon(resources)
        context = CharacterContext(assets / 'context_counts.bin')
        self.decoder = ConsensusPronunciation(assets, dictionary)
        self.lattice = LatticePaths(context, dictionary, 1.15, width=16)
        self.extra = LatticePaths(context, dictionary, 1.15, width=8)
        self.light, self.light_tokenizer = self.load(assets / 'qwen35-tw-ime-08-mlx')
        strong_model = assets / 'qwen3-base'
        if strong_model.is_dir():
            self.large, self.large_tokenizer = self.load(strong_model)
        else:
            self.large, self.large_tokenizer = self.light, self.light_tokenizer
        self.boundary = BoundaryCausal(self.light, self.light_tokenizer, PROMPT)
        causal = self.boundary if self.large is self.light else CachedCausal(self.large, self.large_tokenizer, PROMPT)
        self.beam = PhraseBeam(causal, dictionary, assets / 'qwen3-phonetic-phrase-tokens', 6)
        aliases = json.loads((assets / 'naer-frequency/compiled.json').read_text())['unambiguous_variants']
        self.spelling = ExistingSpelling(aliases)
        self.native_spelling = NativeSpellingProtection(resources, dictionary, context)
        self.variants = ReadingVariantGuard(assets / 'g2pw-v2',
                                           assets / 'unihan17-variant/Unihan_Variants.txt', dictionary)

    @staticmethod
    def load(path):
        # 直接載入本機權重，省去通用載入器額外建立的分詞器與串流解碼器。
        model, _ = load_model(path)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        return model, tokenizer

    def warm(self):
        mlx_conditional_scores(self.light, self.light_tokenizer, [(PROMPT, '輸入法')], 1, separate_tokens=True)
        mlx_conditional_scores(self.large, self.large_tokenizer, [('', '輸入法')], 1)


    def collect(self, left, readings, posterior, native):
        started = time.monotonic()
        lattice = self.lattice.ranked(readings, posterior, limit=8)
        if not lattice:
            word = ''.join(max(row, key=row.get) for row in posterior)
            return {'words': [word], 'menu_size': 1, 'agree': True}
        if len(lattice) == 1 or lattice[0][0] == self.decoder.consensus:
            return {'words': [lattice[0][0]], 'menu_size': 1, 'agree': True}
        base = [word for word, _ in lattice]
        for source in self.decoder.sources:
            if source:
                base.extend(word for word, _ in self.extra.ranked(readings, source, limit=2))
        base = list(dict.fromkeys(base))
        left = left[-36:]
        cached_scores = self.boundary.with_boundary(left, base)
        baseline = sorted((0.45 * score + 1 / (9 + i) for i, score in enumerate(cached_scores[0].tolist())),
                          reverse=True)
        # 以較保守的分差略過多字搜尋，接近時沿用完整模型比較。
        skip_search = baseline[0] - baseline[1] > 1.3 + LIGHT_SCORE_MARGIN
        deadline = started + PHRASE_BUDGET_SECONDS
        if skip_search:
            self.beam.stats['beam_skipped_confident'] += 1
            proposals = []
        else:
            proposals = self.beam.ranked(left, readings, posterior, deadline, prune_per_parent=True)[:4]
        words = list(dict.fromkeys(base + proposals))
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
            light = mlx_conditional_scores(self.light, self.light_tokenizer,
                                           [(PROMPT + left, word) for word in words], len(words), separate_tokens=True)
        plain, fused, initial, final = orders(light, boundary, priors, phonetic, len(base), *RANKING[:3])
        shortlisted = set()
        if plain[initial[0]] - plain[initial[1]] <= 0.9:
            shortlisted.update(initial[:3])
        if fused[final[0]] - fused[final[1]] <= 0.9:
            shortlisted.update(final[:3])
            shortlisted.add(initial[0])
        indices = sorted(shortlisted)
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
                'large': large, 'boundary': boundary, 'priors': priors, 'phonetic': phonetic}

    def decode(self, left, phones, posterior, native):
        short_native = native if len(phones) <= NATIVE_MAXIMUM_SYLLABLES else ''
        menu = self.collect(left, phones, posterior, short_native)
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
        return best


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
            posterior = ranker.decoder.score(prefix, phones)
            if posterior is None:
                break
            text = ranker.decode(prefix, phones, posterior, baseline[first:last])
            if not text:
                break
            clause += text
        if len(clause) == end - start:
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
    mx.set_cache_limit(512 << 20)
    ranker = CommitRanker(args.assets, args.resources)
    ranker.warm()
    serve(ranker, args.profile)


if __name__ == '__main__':
    main()
