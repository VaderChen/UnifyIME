"""在同調、同詞界下，核對原生初稿與兩份繁中用字資料。"""
import math


class NativeEvidence:
    def __init__(self, words, mask, usage, frequencies):
        self.lexicon = words.lexicon
        self.aliases = words.aliases
        self.usage = usage
        self.count = words.count
        self.mask = mask
        # 只保留可能出現在合法同音配對中的詞頻，其餘沿用已載入的詞庫。
        relevant = {ch for pair in mask.form_peers for ch in pair}
        self.frequency = {
            word: value for word, value in frequencies.items()
            if 2 <= len(word) <= 8 and any(c in relevant for c in word)
        }

    def _equivalent(self, before, after):
        return self.aliases.get(before, before) == self.aliases.get(after, after)

    def _attested(self, text, proposal, phones, i):
        """新整詞須在兩種語料都有觀測，任何受影響的舊詞都不得被拆掉。"""
        confirmed = False
        for a in range(max(i-7, 0), i+1):
            for b in range(max(a+2, i+1), min(len(text), a+8)+1):
                old, new = text[a:b], proposal[a:b]
                if self._equivalent(old, new):
                    return False
                entries = self.lexicon.get(''.join(phones[a:b]), {})
                if old in entries or old in self.usage or old in self.frequency:
                    return False
                if new in entries and self.frequency.get(new, 0.) > 0 and self.usage.get(new, 0) >= 4:
                    confirmed = True
        return confirmed

    def _word_lengths(self, text, proposal, phones, i):
        """每個原詞都要在原位置成詞，三字以上的原詞一律保留。"""
        old = new = 0
        for a in range(max(i-7, 0), i+1):
            for b in range(max(a+2, i+1), min(len(text), a+8)+1):
                if self._equivalent(text[a:b], proposal[a:b]):
                    return None
                entries = self.lexicon.get(''.join(phones[a:b]))
                if not entries:
                    continue
                found = proposal[a:b] in entries
                if text[a:b] in entries:
                    if b-a >= 3 or not found:
                        return None
                    old = max(old, b-a)
                if found:
                    new = max(new, b-a)
        return old, new

    def _word_support(self, text, proposal, phones, i):
        spans = self._word_lengths(text, proposal, phones, i)
        return None if spans is None else spans[1] > spans[0]

    def _context(self, text, proposal, left, i):
        """只比較含有改字位置的片段，依序檢查四、三、二字語境。"""
        prefix = left[-3:]
        offset = i + len(prefix)
        before, after = prefix + text, prefix + proposal
        result = []
        for n in (4, 3, 2):
            spans = range(max(0, offset+1-n), min(offset+1, len(before)+1-n))
            a = max((self.count(before[j:j+n]) for j in spans), default=0)
            b = max((self.count(after[j:j+n]) for j in spans), default=0)
            result.append((b > a) - (b < a))
        return result

    def _scores(self, i, old, new, phones, posterior, evidence):
        vector = evidence.get(i)
        if vector is None:
            return None
        tone = posterior[i]
        if old not in tone or new not in tone:
            return None
        # 同一位置的正規化常數相消，直接用先前推論的分數差。
        mask = {ch: float(vector[token]) for token, ch in self.mask.allowed.get(phones[i], {}).items()}
        if old not in mask or new not in mask:
            return None
        if not all(map(math.isfinite, tone.values())) or not all(map(math.isfinite, mask.values())):
            return None
        def leads(row):
            return all(c == new or value < row[new] for c, value in row.items())
        return tone[new]-tone[old], mask[new]-mask[old], leads(tone), leads(mask)

    def _legal(self, old, new, phone):
        allowed = self.lexicon.singles.get(phone, ())
        return (old in allowed and new in allowed and old not in self.mask.simplified
                and new not in self.mask.simplified and not self._equivalent(old, new))

    def _from_native(self, text, phones, left, native, posterior, protected, evidence):
        if native == text:
            return
        for i, (old, new) in enumerate(zip(text, native)):
            if i in protected or old == new or new not in self.mask.variant.get(old, ()):
                continue
            if not self._legal(old, new, phones[i]) or old in left[-24:] + text[:i] + text[i+1:]:
                continue
            proposal = text[:i] + new + text[i+1:]
            if (old, new) in self.mask.form_peers:
                if self._attested(text, proposal, phones, i):
                    yield proposal
            elif (old, new) in self.mask.meaning_peers:
                scores = self._scores(i, old, new, phones, posterior, evidence)
                if scores is None:
                    continue
                f, g, tone, mask = scores
                if tone and mask and f + g >= 3 and self._word_support(text, proposal, phones, i) is not None:
                    yield proposal

    def _rivals(self, text, phones, left, posterior, protected, evidence, menu):
        if menu['agree'] or text not in menu['words']:
            return
        words, sound, fused = menu['words'], menu['phonetic'], menu['fused']
        if not all(map(math.isfinite, fused)) or not all(map(math.isfinite, sound)):
            return
        current = words.index(text)
        for j, candidate in enumerate(words):
            if j == current or len(candidate) != len(text):
                continue
            close = fused[j] >= fused[current]-1 and sum(v >= fused[j] for v in fused) <= 2
            strongest = all(k == j or v < sound[j] for k, v in enumerate(sound))
            if not (close or strongest):
                continue
            i = next((k for k, (a, b) in enumerate(zip(text, candidate)) if a != b), None)
            if i is None or i in protected or text[i+1:] != candidate[i+1:]:
                continue
            old, new = text[i], candidate[i]
            if new in self.mask.variant.get(old, ()) or not self._legal(old, new, phones[i]):
                continue
            scores = self._scores(i, old, new, phones, posterior, evidence)
            if scores is None:
                continue
            f, g, tone, mask = scores
            if f + g < 1 or min(f, g) < -3:
                continue
            growth = self._word_support(text, candidate, phones, i)
            if growth is None:
                continue
            four, three, two = self._context(text, candidate, left, i)
            longer = four > 0 or (four == 0 and three > 0)
            if (close and (tone or mask) and min(f, g) > -1 and longer
                    or close and tone and mask and four == three == 0 and (growth or not left and two > 0)
                    or strongest and growth and two > 0):
                yield candidate

    def select(self, text, phones, left, native, posterior, protected, evidence, menu):
        if not native or not 2 <= len(text) == len(phones) == len(native) == len(posterior):
            return text
        choices = set(self._from_native(text, phones, left, native, posterior, protected, evidence))
        if evidence:
            choices.update(self._rivals(text, phones, left, posterior, protected, evidence, menu))
        return choices.pop() if len(choices) == 1 else text
