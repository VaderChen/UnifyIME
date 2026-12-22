"""以初稿和同調模型核對無前文的首字及非最佳分詞的重疊詞。"""
import math


def first_character(text, phones, native, posterior, protected, evidence, mask, lexicon):
    if not text or not native or not len(text) == len(native) == len(phones) == len(posterior):
        return text
    before, after = text[0], native[0]
    if (before == after or 0 in protected or before in mask.simplified or after in mask.simplified
            or after in mask.variant.get(before, ())):
        return text
    vector = evidence.get(0)
    if vector is None:
        return text
    phone = phones[0]
    allowed = lexicon.singles.get(phone, ())
    sound = posterior[0]
    if before not in allowed or after not in allowed or before not in sound or after not in sound:
        return text
    if not all(map(math.isfinite, sound.values())) or any(v >= sound[after] for c, v in sound.items() if c != after):
        return text
    scores = {c: float(vector[t]) for t, c in mask.allowed.get(phone, {}).items()}
    if (before not in scores or after not in scores or not all(map(math.isfinite, scores.values()))
            or any(v >= scores[after] for c, v in scores.items() if c != after)):
        return text
    proposal = after + text[1:]
    for end in range(2, min(len(text), 8) + 1):
        entries = lexicon.get(''.join(phones[:end]))
        if not entries:
            continue
        if text[:end] in entries and (end >= 3 or proposal[:end] not in entries):
            return text
    # 兩個模型都須單獨勝出，平均對數分數還要至少高出 1。
    gain = (sound[after] - sound[before]) + (scores[after] - scores[before])
    return proposal if gain >= 2. else text


def supported(original, proposal, count):
    if len(original) != len(proposal):
        return False
    changed = [i for i, (old, new) in enumerate(zip(original, proposal)) if old != new]
    if len(changed) != 1:
        return False
    i = changed[0]
    # 優先看較長的視窗。只比較真正涵蓋改字的搭配，原句較強就保留。
    for width in (4, 3):
        windows = range(max(i-width+1, 0), min(i+1, len(original)-width+1))
        old = max((count(original[a:a+width]) for a in windows), default=0)
        new = max((count(proposal[a:a+width]) for a in windows), default=0)
        if old or new:
            return new >= old
    return True


def _essential(text, phones, lexicon):
    """保護每一條同分最佳路徑，也一律保護三字以上的原詞。"""
    n = len(text)
    spans = [[] for _ in range(n)]
    left = [0] * (n + 1)
    right = [0] * (n + 1)
    # 單字零分，詞長二到八的分數為長度平方。
    for a in range(n):
        left[a+1] = max(left[a+1], left[a])
        for b in range(a+2, min(n, a+8) + 1):
            entries = lexicon.get(''.join(phones[a:b]))
            if entries and text[a:b] in entries:
                weight = (b - a) ** 2
                spans[a].append((b, weight, entries))
                left[b] = max(left[b], left[a] + weight)
    result = []
    for a in range(n-1, -1, -1):
        right[a] = right[a+1]
        for b, weight, entries in spans[a]:
            right[a] = max(right[a], weight + right[b])
            if b-a >= 3 or left[a] + weight + right[b] == left[n]:
                result.append((a, b, entries))
    return result


def _drops_pair(text, phones, lexicon, i, char):
    for a in (i-1, i):
        if a < 0 or a+2 > len(text):
            continue
        entries = lexicon.get(phones[a] + phones[a+1])
        if entries and text[a:a+2] in entries:
            pair = char + text[i+1] if i == a else text[i-1] + char
            if pair not in entries:
                return True
    return False


def overlap_candidate(text, phones, native, posterior, protected, evidence, mask, lexicon):
    n = len(text)
    if n < 3 or n != len(phones) or n != len(posterior) or not evidence:
        return text
    essential = None
    winner = None
    for i, vector in evidence.items():
        if vector is None or not 0 <= i < n or i in protected:
            continue
        row = posterior[i]
        phone = phones[i]
        old = text[i]
        legal = lexicon.singles.get(phone, ())
        if old not in legal or old in mask.simplified or old not in row or not math.isfinite(row[old]):
            continue
        candidates = [c for c, value in row.items()
                      if c != old and math.isfinite(value) and value >= row[old] - 1.
                      and c in legal and c not in mask.simplified and c not in mask.variant.get(old, ())
                      and _drops_pair(text, phones, lexicon, i, c)]
        if not candidates:
            continue
        scores = {c: float(vector[token]) for token, c in mask.allowed.get(phone, {}).items()}
        if old not in scores or not all(map(math.isfinite, scores.values())):
            continue
        best = max(scores.values())
        initial = native[i] if native and len(native) == n else None
        for char in candidates:
            if char not in scores or scores[char] < scores[old] - 1.:
                continue
            if char != initial and scores[char] < best:
                continue
            if row[char] <= row[old] and scores[char] <= scores[old]:
                continue
            if essential is None:
                essential = _essential(text, phones, lexicon)
            proposal = text[:i] + char + text[i+1:]
            # 所有原最佳路徑依舊可行，改字後的最佳分數必然不減。
            # 三字以上的完整詞保留原寫法，即使詞庫也收錄另一個同音詞。
            if any(a <= i < b and (b-a >= 3 or proposal[a:b] not in entries)
                   for a, b, entries in essential):
                continue
            if winner is not None:
                return text
            winner = proposal
    return winner or text


def prefix_supported(text, proposal, native, count):
    """初稿其餘位置也有分歧時，要求句首搭配另有兩位元的支持。"""
    if len(text) < 2:
        return False
    ratio = 1 if text[1:] == native[1:] else 4
    return count(proposal[:2]) + 1 >= ratio * (count(text[:2]) + 1)


def select(text, phones, left, native, posterior, protected, evidence, mask, words):
    """只用前序檢查沒有改字的分數，一個子句最多改一字。"""
    if not left:
        first = first_character(text, phones, native, posterior, protected, evidence, mask, words.lexicon)
        if first != text:
            return first if prefix_supported(text, first, native, words.count) else text
    candidate = overlap_candidate(text, phones, native, posterior, protected, evidence, mask, words.lexicon)
    if candidate != text and supported(text, candidate, words.count):
        return candidate
    return text
