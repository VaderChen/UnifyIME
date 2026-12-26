"""前文用詞。使用者在同一份文件寫過的人名、術語和代名詞，之後通常會再用。"""
from lattice import MISSING
LENGTH = 500      # 查看的前文字數
SPANS = 16        # 每句最多試用的前文片段數
RECALLED = 4      # 另外加入比較的候選數
COMMON = 5.0      # 字元機率的負對數低於此值的字太常見，重複出現不算線索


class Document:
    def __init__(self, left, lattice):
        self.text = left[-LENGTH:]
        self.lattice = lattice
        self.pairs = {self.text[i:i + 2] for i in range(len(self.text) - 1)}
        self.characters = set(self.text)

    def rarity(self, char, history=0):
        """字元機率的負對數，越大越少見。"""
        return -self.lattice.log_probability(history << 16 | ord(char)) if ord(char) < 1 << 16 else 0.0

    def agreement(self, text):
        """傳回候選與前文相同的詞、字各有多少。越少見的，重複出現越不像巧合。"""
        phrases = sum(min(8.0, self.rarity(b, ord(a))) for a, b in zip(text, text[1:]) if a + b in self.pairs)
        characters = sum(min(6.0, max(0.0, self.rarity(char) - COMMON)) for char in text if char in self.characters)
        return phrases / 4, characters / 2

    def spans(self, readings):
        """傳回前文中逐字讀音相符、至少兩字的（起點, 終點, 文字），包含較短的部分。"""
        singles = self.lattice.lex.singles
        matches = [[char in chars for char in self.text] for chars in (singles.get(r, ()) for r in readings)]
        found = set()
        for start in range(len(readings) - 1):
            for position in range(len(self.text) - 1):
                end = start
                while (end < len(readings) and position + end - start < len(self.text)
                       and matches[end][position + end - start]):
                    end += 1
                    if end - start >= 2:
                        found.add((start, end, self.text[position:position + end - start]))
        return found

    def variants(self, text, readings, posterior, quick):
        """把 text 換成前文寫過的詞，最多換兩處，依 quick 的分數由高到低傳回。"""
        def support(span):
            start, end, word = span
            sound = sum(max(row.get(char, MISSING), MISSING) for row, char in zip(posterior[start:end], word))
            return 0.3 * sound + 1.5 * (end - start - 1)

        spans = sorted((span for span in self.spans(readings) if span[2] != text[span[0]:span[1]]),
                       key=lambda span: (-support(span), span))[:SPANS]
        scored, beam = {text: 0.0}, [text]
        for _ in range(2):
            new = dict.fromkeys(base[:start] + word + base[end:] for base in beam for start, end, word in spans)
            new = {word: quick(word) for word in new if word not in scored}
            scored.update(new)
            beam = sorted(new, key=lambda word: (-new[word], word))[:3]
        del scored[text]
        return sorted(scored, key=lambda word: (-scored[word], word))
