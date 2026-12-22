"""依前後文反查罕用讀音。既有選字和校正都保留原句時才使用。"""
import json
import math
import re

from reading import MAXIMUM_OLD, MINIMUM_NEW, probability


class ReadingContext:
    def __init__(self, path, words, mask, model):
        if not 16 < path.stat().st_size <= 512 * 1024:
            raise ValueError('讀音統計長度無效')
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or data.get('format') != 1:
            raise ValueError('讀音統計版本不符')
        total, primary, unusual = (data.get(k) for k in ('total', 'primary', 'unusual'))
        if not all(isinstance(d, dict) and d for d in (total, primary, unusual)):
            raise ValueError('缺少讀音統計')
        phone = re.compile('[ㄅ-ㄩ]{1,3}[ˊˋˇ˙]?')
        if (total.keys() != primary.keys() | unusual.keys()
                or any(len(c) != 1 or type(v) is not int or v < 1 for c, v in total.items())
                or any(not isinstance(p, str) or not phone.fullmatch(p) for p in primary.values())):
            raise ValueError('常用讀音統計無效')
        for c, values in unusual.items():
            if (total[c] < 20 or not isinstance(values, list) or not values or primary.get(c) in values
                    or not all(isinstance(p, str) and phone.fullmatch(p) and p in model.labels.get(c, {})
                               for p in values)):
                raise ValueError('罕用讀音統計無效')
        self.primary = primary
        self.unusual = unusual
        self.lex = words.lexicon
        self.mask = mask
        self.model = model

    def preserves_words(self, text, phones, i, char):
        updated = text[:i] + char + text[i+1:]
        for start in range(max(0, i-7), i+1):
            for end in range(max(i+1, start+2), min(len(text), start+8)+1):
                entries = self.lex.get(''.join(phones[start:end]))
                if entries and text[start:end] in entries and updated[start:end] not in entries:
                    return False
        return True

    def propose(self, text, phones, i, row, vector):
        old = text[i]
        phone = phones[i]
        allowed = self.lex.singles.get(phone, ())
        if old not in allowed or old in self.mask.simplified or old not in row or not math.isfinite(row[old]):
            return None
        scores = {c: float(vector[token]) for token, c in self.mask.allowed.get(phone, {}).items()}
        if old not in scores or not all(map(math.isfinite, scores.values())):
            return None
        alternatives = (c for c in row if c != old and self.primary.get(c) == phone
                        and c in scores and c in allowed and math.isfinite(row[c])
                        and c not in self.mask.simplified and c not in self.mask.variant.get(old, ())
                        and self.preserves_words(text, phones, i, c))
        candidate = max(alternatives, key=lambda c: (row[c], c), default=None)
        if candidate is None or row[candidate] < row[old] - 4 or scores[candidate] < scores[old] - 1:
            return None
        return candidate

    @staticmethod
    def valid_distribution(values):
        return (all(0. <= x <= 1. for x in values.values())
                and math.isclose(sum(values.values()), 1., abs_tol=.001))

    def select(self, text, phones, left, posterior, protected, evidence):
        if len(text) != len(phones) or len(text) != len(posterior):
            return text
        prefix = left[-16:]
        line = prefix + text
        plans = []
        queries = []
        for i, (old, phone) in enumerate(zip(text, phones)):
            if i in protected or phone not in self.unusual.get(old, ()):
                continue
            vector = evidence.get(i)
            if vector is None or posterior[i].get(old, 0.) >= math.log(.99):
                continue
            candidate = self.propose(text, phones, i, posterior[i], vector)
            if candidate is None:
                continue
            before = line, len(prefix) + i
            modified = text[:i] + candidate + text[i+1:]
            after = None
            if phone in self.model.labels.get(candidate, {}):
                after = prefix + modified, len(prefix) + i
                queries.append(after)
            elif self.model.single.get(candidate) != phone:
                continue
            queries.append(before)
            plans.append((before, after, phone, modified))
        if not plans:
            return text
        values = self.model.probabilities(queries)
        winner = None
        for before, after, phone, modified in plans:
            # 只要原字的同音節仍合理就保留，替換字則必須連聲調都符合。
            original = values[before]
            if (phone not in original or not self.valid_distribution(original)
                    or probability(original, phone) > MAXIMUM_OLD):
                continue
            if after is not None and (not self.valid_distribution(values[after])
                                      or values[after].get(phone, 0.) < MINIMUM_NEW):
                continue
            if winner is not None:
                return text
            winner = modified
        return winner or text
