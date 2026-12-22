"""輪流遮住左右各四字，量測更換同音字後，原有鄰字的對數機率變化。"""
import math


def neighbors(mask, text, left, i, new):
    import mlx.core as mx
    letters = left[-24:] + text
    before = [101] + [mask.vocab.get(c, 100) for c in letters] + [102]
    mid = 1 + len(letters) - len(text) + i
    sequences, positions, labels = [], [], []
    offsets = []
    for shift in (-4, -3, -2, -1, 1, 2, 3, 4):
        pos = mid + shift
        if 1 <= pos < len(before)-1 and before[pos] != 100:
            offsets.append(shift)
            for token in (before[mid], mask.vocab[new]):
                ids = before.copy()
                ids[mid] = token
                ids[pos] = 103
                sequences.append(ids)
                labels.append(before[pos])
                positions.append(pos)
    if not sequences:
        return {}
    logits = mask.logits(mx.array(sequences, dtype=mx.int32), mx.array(positions, dtype=mx.int32))
    scores = logits[mx.arange(len(labels)), mx.array(labels)] - mx.logsumexp(logits, axis=-1)
    values = scores.tolist()
    if not all(map(math.isfinite, values)):
        return None
    return {off: values[2*j+1] - values[2*j] for j, off in enumerate(offsets)}


def _candidates(text, phones, left, native, posterior, protected, evidence, guard, menu):
    """只展開單字首選。先檢查詞界與讀音，再安排額外遮罩。"""
    mask = guard.mask
    for i, vector in evidence.items():
        if vector is None or i in protected:
            continue
        old = text[i]
        phone = phones[i]
        tone = posterior[i]
        allowed = mask.allowed.get(phone)
        if (not allowed or old not in tone or tone[old] >= math.log(.99)
                or old in left[-24:] + text[:i] + text[i+1:]):
            continue
        best_sound = max(tone, key=tone.get)
        best_mask = allowed[max(allowed, key=vector.__getitem__)]
        for new in dict.fromkeys((best_mask, best_sound)):
            if old == new or not guard._legal(old, new, phone):
                continue
            related = (old, new) in mask.meaning_peers
            if not related and new in mask.variant.get(old, ()):
                continue
            scores = guard._scores(i, old, new, phones, posterior, evidence)
            if scores is None:
                continue
            f, g, sound, masked = scores
            if not (sound or masked) or min(f, g) < -5 or f+g < -3:
                continue
            candidate = text[:i] + new + text[i+1:]
            spans = guard._word_lengths(text, candidate, phones, i)
            if spans is None:
                continue
            before, after = spans
            # 字形等價和直接繁簡關聯由原生保護層處理。語義關聯獨立檢查。
            if related:
                if new == native[i]:
                    yield i, new, 'native', g
                elif min(f, g) > -1 and f+g > 0:
                    yield i, new, 'semantic', g
                continue
            strong = masked and g >= 2 and f+g >= 0
            phonetic = sound and f > 0 and g > -.5 and i+2 < len(text)
            missing = (not before and masked and g > 0 and i+1 < len(text)
                       and (not after or g >= 2) and candidate not in menu['words'])
            if strong or phonetic or missing:
                yield i, new, (strong, phonetic, missing), g


def _supported(changes, kind, gap):
    """比較前後各四字的預測變化。缺少的鄰字不提供分數。"""
    left = [changes.get(-j, 0.) for j in range(1, 5)]
    right = [changes.get(j, 0.) for j in range(1, 5)]
    near = left[0] + right[0]
    outer = left[1] + right[1]
    wide = near + outer
    lhs, rhs = sum(left), sum(right)
    total = lhs + rhs
    local = near >= 0 and wide > 1 and total > 0
    if kind == 'native':
        return local
    if kind == 'semantic':
        return near > 0 and outer >= 0 and total > 0
    strong, phonetic, missing = kind
    if strong and local:
        return True
    if near <= 0 or wide <= 0:
        return False
    if strong and lhs > 0 and rhs > 0:
        return True
    if phonetic and right[1] > 0 and (wide + near) / 2 + gap >= 3:
        return True
    if missing and outer >= 0:
        weighted = sum((x+y)/distance for distance, (x, y) in enumerate(zip(left, right), 1))
        return gap + weighted >= 3
    return False


def select(text, phones, left, native, posterior, protected, evidence, menu, guard, stats, cache=None):
    if not native or not 2 <= len(text) == len(phones) == len(posterior) == len(native):
        return text
    # 任何可比較位置缺少可信分數，都不能靠刪去它讓其他位置勝出。
    for i, vector in evidence.items():
        if i in protected or vector is None:
            continue
        allowed = guard.mask.allowed.get(phones[i], {})
        if (not all(map(math.isfinite, posterior[i].values()))
                or not all(math.isfinite(float(vector[token])) for token in allowed)):
            stats['extensions_invalid'] += 1
            return text
    candidates = list(_candidates(text, phones, left, native, posterior, protected, evidence, guard, menu))
    if len(candidates) > 2:
        stats['extensions_ambiguous'] += 1
        return text
    proposal = None
    for i, new, kind, gap in candidates:
        changes = neighbors(guard.mask, text, left, i, new)
        stats['extensions_compared'] += 1
        # 一個方案缺少可靠分數時，不能把另一個當作唯一勝者。
        if changes is None or not all(map(math.isfinite, changes.values())):
            stats['extensions_invalid'] += 1
            return text
        if cache is not None:
            cache[i, new] = changes
        if not _supported(changes, kind, gap):
            continue
        if proposal is not None:
            stats['extensions_tied'] += 1
            return text
        proposal = i, new, changes
    if proposal is None:
        return text
    i, new, changes = proposal
    # 原位和初稿相同時，不只依賴前文改字。缺少右鄰也保留原字。
    if text[i] == native[i] and sum(changes.get(j, 0.) for j in range(1, 5)) <= 0.:
        stats['extensions_preserved'] += 1
        return text
    return text[:i] + new + text[i+1:]
