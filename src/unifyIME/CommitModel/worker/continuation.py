"""先用既有同調及遮罩分數篩選，僅在局部語境支持時檢查後文。"""
import math
import re

HAN = re.compile(r'[\u3400-\u9fff]+')


def _attested(text, proposal, phones, left, i, guard):
    has_word = False
    for a in range(max(i-7, 0), i+1):
        for b in range(max(i+1, a+2), min(len(text), a+8)+1):
            old, new = text[a:b], proposal[a:b]
            entries = guard.lexicon.get(''.join(phones[a:b]), {})
            if (guard._equivalent(old, new) or old in entries
                    or old in guard.frequency or old in guard.usage):
                return False
            has_word |= new in entries
    if not has_word:
        return False
    # 最長有足夠觀測的長度優先。同長度任一搭配較弱就不改。
    prefix = left[-3:]
    before, after = prefix + text, prefix + proposal
    offset = len(prefix) + i
    for n in (4, 3, 2):
        seen = supported = False
        for a in range(max(offset+1-n, 0), min(len(before)+1-n, offset+1)):
            token = before[a:a+n]
            if not HAN.fullmatch(token):
                continue
            old, new = guard.count(token), guard.count(after[a:a+n])
            if max(old, new) < 4:
                continue
            if new < old:
                return False
            seen = True
            supported |= new + 1 >= 2 * (old + 1)
        if seen:
            return supported
    return False


def _choices(text, phones, left, native, posterior, protected, evidence, guard):
    mask = guard.mask
    for i, vector in evidence.items():
        if i in protected or vector is None:
            continue
        old, phone, tone = text[i], phones[i], posterior[i]
        scores = {c: float(vector[j]) for j, c in mask.allowed.get(phone, {}).items()}
        if not all(map(math.isfinite, scores.values())) or not all(map(math.isfinite, tone.values())):
            yield None
            return
        if old == native[i] and i+1 == len(text):
            continue
        other = left[-24:] + text[:i] + text[i+1:]
        if old in other or old not in tone or tone[old] >= math.log(.99):
            continue
        if old not in scores:
            continue
        pool = {native[i]}
        for row in (tone, scores):
            leaders = sorted(row, key=row.get, reverse=True)[:4]
            for c in leaders[:3]:
                if len(leaders) < 4 or row[c] > row[leaders[3]]:
                    pool.add(c)
        for c in sorted(pool):
            if old == c or c not in scores or c not in tone or not guard._legal(old, c, phone):
                continue
            f, g = tone[c] - tone[old], scores[c] - scores[old]
            if not math.isfinite(f+g) or min(f, g) < -5 or f+g < -3:
                continue
            proposal = text[:i] + c + text[i+1:]
            if (old, c) in mask.form_peers:
                # 字形還原只採用原生且兩種分數各自唯一第一的選項。
                if (native[i] == c and min(f, g) > 0
                        and all(ch == c or score < row[c] for row in (tone, scores) for ch, score in row.items())
                        and _attested(text, proposal, phones, left, i, guard)):
                    yield i, c, f, g, 'form'
                continue
            related = (old, c) in mask.meaning_peers
            if c in other or not related and c in mask.variant.get(old, ()):
                continue
            spans = guard._word_lengths(text, proposal, phones, i)
            if spans is None:
                continue
            before, after = spans
            close = not before and i+1 < len(text) and min(f, g) > -1
            detached = not before and i+1 < len(text) and native[i] != c and g > 0
            restore = native == proposal and f+g > 0
            if related or after > before or close or detached or restore:
                yield i, c, f, g, (related, after > before, close, detached, restore)


def _mask_gaps(mask, text, left, i, new, offsets):
    """額外遮掉相鄰位置，或單獨取本子句比較。"""
    import mlx.core as mx
    letters = left[-24:] + text
    row = [101] + [mask.vocab.get(c, 100) for c in letters] + [102]
    pos = len(letters) - len(text) + i + 1
    rows = []
    for d in offsets:
        ids = row.copy()
        ids[pos] = 103
        if 1 <= pos+d < len(ids)-1:
            ids[pos+d] = 103
        rows.append(ids)
    scores = mask.logits(mx.array(rows, dtype=mx.int32), mx.array([pos]*len(rows), dtype=mx.int32))
    return (scores[:, mask.vocab[new]] - scores[:, row[pos]]).tolist()


def _conditional(model, tokenizer, text, left, i, new, restore):
    """各自計算改動單字及其後最多四字的對數機率，候選使用相同的分詞邊界。"""
    from language import PROMPT, mlx_conditional_scores
    before = PROMPT + left[-24:] + text[:i]
    after = text[i+1:i+5] or '。'
    requests = []
    for ch in (text[i], new):
        requests.extend(((before, ch), (before+ch, after)))
        if restore:
            # 只在原生與本句差一字時核對。評估兩個合法字，不產生自由文字。
            blank = left[-24:] + text[:i] + '□' + text[i+1:] + '\n請填入方框中的一個中文字：'
            requests.append((blank, ch))
    values = mlx_conditional_scores(model, tokenizer, requests, len(requests), separate_tokens=True)
    if restore:
        a, b, x, c, d, y = values
        return c-a, d-b, y-x
    a, b, c, d = values
    return c-a, d-b, 0.


def _accept(model, tokenizer, mask, text, left, native, choice, changes, stats):
    i, new, f, g, (related, growth, close, detached, restore) = choice
    lhs = sum(v for d, v in changes.items() if d < 0)
    rhs = sum(v for d, v in changes.items() if d > 0)
    near = changes.get(-1, 0.) + changes.get(1, 0.)
    growth = growth and (lhs > 0 or near > 0 and lhs+rhs > 0)
    restore = restore and (not left or lhs > 0)
    if not (related or growth or restore or rhs > 0 and (close or detached)):
        return False
    prior, following, blank = _conditional(model, tokenizer, text, left, i, new, restore)
    if restore:
        stats['continuation_cloze'] += 1
    stats['continuation_calls'] += 1
    joint = prior + following
    if not all(map(math.isfinite, (prior, following, joint, blank))):
        return None
    # 原生與已選字相同時，實際右鄰或預測後文至少有一方支持。
    if text[i] == native[i] and rhs <= 0 and following <= 0:
        return False
    if restore and blank > 1 and joint > 0:
        return True
    if close and rhs > 0 and following > 1 and following+f+g > 2:
        return True
    if growth and (near > 0 and lhs+rhs > 0 and joint >= 1 and joint+f+g > 2
                   or lhs > 0 and prior > 1 and prior+f+g > 2):
        return True
    if detached and rhs > 0 and following > 0:
        empty = _mask_gaps(mask, text, '', i, new, (0,))[0] if left else g
        if not math.isfinite(empty):
            return None
        if empty > 0 and (empty+g)/2 + f + following > 2:
            return True
    if related and joint > 1:
        l, r = _mask_gaps(mask, text, left, i, new, (-1, 1))
        if not all(map(math.isfinite, (l, r))):
            return None
        average = (g+l+r)/3
        return average > 0 and average+f+joint > 4
    return False


def select(text, phones, left, native, posterior, protected, evidence, guard, stats, model, tokenizer, cache):
    from extensions import neighbors
    if not native or not 2 <= len(text) == len(phones) == len(native) == len(posterior):
        return text
    choices = list(_choices(text, phones, left, native, posterior, protected, evidence, guard))
    if None in choices:
        stats['continuation_invalid'] += 1
        return text
    if len(choices) > 2:
        stats['continuation_ambiguous'] += 1
        return text
    winner = None
    for choice in choices:
        i, new, _, _, kind = choice
        if kind != 'form':
            changes = cache.get((i, new))
            if changes is None:
                changes = neighbors(guard.mask, text, left, i, new)
                stats['continuation_compared'] += 1
            else:
                stats['continuation_reused'] += 1
            decision = None
            if changes and all(map(math.isfinite, changes.values())):
                decision = _accept(model, tokenizer, guard.mask, text, left, native, choice, changes, stats)
            if decision is None:
                stats['continuation_invalid'] += 1
                return text
            if not decision:
                continue
        if winner is not None:
            stats['continuation_ambiguous'] += 1
            return text
        winner = text[:i] + new + text[i+1:]
    return winner or text
