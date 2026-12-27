import Foundation

/// 中英混打的整串切分。中文詞和英文詞的詞頻換算成同一種對數機率，
/// 再找出整串按鍵最可能的組合。各位置的結果只取決於前面的按鍵，續打時沿用。
enum MixedSegmentation {
    /// 一個音節或一個英文詞的按鍵。
    struct Unit: Hashable {
        let keys: String
        let isEnglish: Bool
    }

    /// 使用者可能打全聲調，也可能常省略聲調。兩種習慣各算一次，整串取較合理的一種。
    private struct Habit {
        let prior: Double
        let firstOmission: Double
        let nextOmission: Double
        let typedTone: Double
    }

    private struct Edge {
        let start: Int
        /// 依 habits 的順序。
        let scores: [Double]
        /// 同一段按鍵可能是不同音節數的詞，例如 ㄓㄨㄞˋ 是「拽」，也是「之外」。
        let words: [(syllables: Int, scores: [Double])]
    }

    private struct EnglishEdge {
        let start: Int
        let score: Double
        /// 接在中文之後的分數。前文出現過的詞較高。
        let scoreAfterChinese: Double
        let isKnown: Bool
        /// 前文以空格分開寫的詞組，記錄各詞的長度。
        let words: [Int]?
    }

    private struct LatticeKey: Hashable {
        let keys: [UInt8]
        let preceding: PrecedingEnglish
    }

    private struct Step {
        var score = -Double.infinity
        var start = 0
        var followsEnglish = false
    }

    private struct Lattice {
        var chinese: [[Edge]] = [[]]
        var english: [[EnglishEdge]] = [[]]
        /// 每種習慣各有「以中文結尾」和「以英文結尾」兩個最佳結果。
        var best: [[[Step]]] = [habits.map { [Step(score: -$0.prior), Step()] }]
    }

    // 參數由混打與純中文開發語料選出。分數都是自然對數。
    private static let habits = [
        Habit(prior: 0, firstOmission: 4.5, nextOmission: 2, typedTone: 0),
        Habit(prior: 2, firstOmission: 1.5, nextOmission: 0.3, typedTone: 0.4),
    ]
    private static let singleCharacter = 1.3
    private static let toEnglish = 5.5
    private static let nextEnglish = 3.0
    private static let unknownWord = 4.75
    private static let unknownLetter = 2.8
    /// 前文已有的英文詞，再出現一次的機會遠高於一般詞頻。
    private static let precedingWord = 2.0
    /// 前文寫過 log in to，不代表 into 也要分開。去掉空格後仍是常用詞的詞組不採用。
    private static let commonWord = -12.0
    private static let pendingSyllable = 6.0
    private static let pendingWord = 11.0
    /// 完整英文之後的零星字母可能是下一個詞，也可能是注音。兩者同分時保留原切法。
    private static let pendingNextWord = pendingSyllable - nextEnglish
    private static let unseenCount = 0.3
    private static let personalCount = 1000.0
    /// 四個音節各打滿四鍵。更長的詞可由較短的詞接成，不影響中英文範圍。
    private static let maximumKeys = PrecedingEnglish.maximumLetters
    /// 分數幾乎相同時，保留逐段判斷的結果。
    private static let margin = 0.3
    /// 逐鍵切出的音節多半正確，另一種切法要明顯較合理才更換。
    private static let syllableMargin = 3.0
    /// 分數相差在此範圍內的切法，交給本機模型依整句內容比較。
    private static let alternativeMargin = 5.0
    /// 和語言模型的分數相加時，英文部分的權重。語言模型已經看過同一個英文詞。
    private static let englishWeight = 0.8
    static let alternativeLimit = 4

    private static let cache = BoundedLRUCache<LatticeKey, Lattice>(capacity: 32)
    private static let lexicon = SessionCtl.traditionalChineseProvider.lexicon
    private static let weights = LexiconStore.loadPhraseContextStats().readingSurfaceWeights
    /// 詞庫多字詞總詞頻的自然對數。只影響中英文分數的相對高低，詞庫小幅更新時不必重算。
    private static let logTotal = 15.78
    private static let symbols: [Unicode.Scalar?] = (0..<128).map { code in
        SessionCtl.bopomofoMap[String(UnicodeScalar(UInt8(code)))]?.unicodeScalars.first
    }
    /// 每個去調音節各聲調最常用的字。
    private static let syllables: [String: [(tone: Unicode.Scalar?, character: String, score: Double)]] = {
        var result: [String: [(tone: Unicode.Scalar?, character: String, score: Double)]] = [:]
        for base in BopomofoOrderCorrection.knownBases {
            for mark in ["", "ˊ", "ˇ", "ˋ", "˙"] {
                var best: (character: String, score: Double)?
                for character in lexicon.commonCharacterMap[base + mark] ?? [] where character.utf16.count == 1 {
                    if let score = ChineseCharacterContext.frequency(of: character), score > best?.score ?? -.infinity {
                        best = (character, score)
                    }
                }
                if let best { result[base, default: []].append((mark.unicodeScalars.first, best.character, best.score)) }
            }
        }
        return result
    }()
    private static let syllablePrefixes = Set(syllables.keys.flatMap { base in
        (1...base.count).map { String(base.prefix($0)) }
    })

    /// 第一聲沒有字的音節省略聲調時，取同音節各聲調中最常用的字，例如 ㄖㄣ 為「人」。
    static func commonCharacter(forToneless reading: String) -> String? {
        syllables[reading]?.max { $0.score < $1.score }?.character
    }

    /// 選字窗使用的完整清單，依常用程度排列。
    static func commonCharacters(forToneless reading: String) -> [String] {
        guard let tones = syllables[reading] else { return [] }
        var scores: [String: Double] = [:]
        for entry in tones {
            for character in lexicon.commonCharacterMap[reading + (entry.tone.map(String.init) ?? "")] ?? []
            where character.count == 1 {
                if let score = ChineseCharacterContext.frequency(of: character) { scores[character] = score }
            }
        }
        return scores.sorted { ($0.value, $1.key) > ($1.value, $0.key) }.map(\.key)
    }

    private static func isTone(_ scalar: Unicode.Scalar) -> Bool {
        scalar == "ˊ" || scalar == "ˇ" || scalar == "ˋ" || scalar == "˙"
    }

    /// 傳回更合理的英文範圍。原切法已經夠好，或按鍵超出可比較的範圍時傳回 nil。
    static func englishRanges(in raw: String, replacing current: [Range<Int>],
                              preceding: PrecedingEnglish = .none) -> [Range<Int>]? {
        let keys = Array(raw.utf8)
        guard keys.count >= 2, keys.allSatisfy({ $0 < 128 && (symbols[Int($0)] != nil || $0 == 32) }) else { return nil }
        let lattice = lattice(for: keys, preceding: preceding)
        var best = -Double.infinity
        var ranges: [Range<Int>] = []
        for habit in habits.indices {
            for (step, isEnglish) in finalSteps(keys, lattice.best, habit: habit) where step.score > best {
                best = step.score
                ranges = path(to: keys.count, step: step, isEnglish: isEnglish, lattice: lattice, habit: habit)
            }
        }
        guard best > -.infinity, ranges != current,
              best >= score(keys, lattice, english: current, preceding: preceding) + margin else { return nil }
        return ranges
    }

    /// 句尾可能還沒打完，另外考慮未完成的音節和英文詞。
    private static func finalSteps(_ keys: [UInt8], _ best: [[[Step]]], habit: Int) -> [(Step, Bool)] {
        let end = keys.count
        var chinese = best[end][habit][0]
        var english = best[end][habit][1]
        for start in max(0, end - 3)..<end {
            let previous = best[start][habit]
            let isEnglish = previous[1].score > previous[0].score
            let score = max(previous[0].score, previous[1].score) + pending(keys[start..<end])
            if score > chinese.score { chinese = Step(score: score, start: start, followsEnglish: isEnglish) }
        }
        for start in stride(from: end - 1, through: max(0, end - maximumKeys), by: -1) {
            guard isLetter(keys[start]) else { break }
            let score = best[start][habit][0].score + pendingEnglish(keys[start..<end])
            if score > english.score { english = Step(score: score, start: start, followsEnglish: false) }
        }
        return [(chinese, false), (english, true)]
    }

    private static func path(to end: Int, step: Step, isEnglish: Bool, lattice: Lattice, habit: Int) -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        var (end, step, isEnglish) = (end, step, isEnglish)
        while end > 0 {
            if isEnglish {
                var wordEnd = end
                // 依前文的寫法分開。詞組只接在中文後面。
                let edge = step.followsEnglish ? nil : lattice.english[end].first { $0.start == step.start }
                for length in edge?.words?.dropFirst().reversed() ?? [] {
                    ranges.append((wordEnd - length)..<wordEnd)
                    wordEnd -= length
                }
                ranges.append(step.start..<wordEnd)
            }
            end = step.start
            isEnglish = step.followsEnglish
            step = lattice.best[end][habit][isEnglish ? 1 : 0]
        }
        return ranges.reversed()
    }

    private static func lattice(for keys: [UInt8], preceding: PrecedingEnglish) -> Lattice {
        let key = LatticeKey(keys: keys, preceding: preceding)
        if let cached = cache.value(for: key) { return cached }
        // 退格後可重用較短的結果，連續輸入則只補上新的按鍵。
        var known = keys.count - 1
        var result = Lattice()
        while known > 0 {
            if let cached = cache.value(for: LatticeKey(keys: Array(keys[..<known]), preceding: preceding)) { result = cached; break }
            known -= 1
        }
        for end in (known + 1)...keys.count {
            var chinese: [Edge] = []
            var english: [EnglishEdge] = []
            var steps = habits.map { _ in [Step(), Step()] }
            var letters = true
            for start in stride(from: end - 1, through: max(0, end - maximumKeys), by: -1) {
                let slice = keys[start..<end]
                let previous = result.best[start]
                if let edge = chineseEdge(slice) {
                    chinese.append(edge)
                    let scores = edge.scores
                    for habit in habits.indices {
                        let afterEnglish = previous[habit][1].score > previous[habit][0].score
                        let score = max(previous[habit][0].score, previous[habit][1].score) + scores[habit]
                        if score > steps[habit][0].score {
                            steps[habit][0] = Step(score: score, start: start, followsEnglish: afterEnglish)
                        }
                    }
                }
                letters = letters && isLetter(keys[start])
                guard letters, slice.count >= 2 else { continue }
                let word = englishScore(slice, preceding: preceding)
                english.append(EnglishEdge(start: start, score: word.score,
                                           scoreAfterChinese: word.scoreAfterChinese, isKnown: word.isKnown, words: word.words))
                for habit in habits.indices {
                    let afterChinese = previous[habit][0].score - toEnglish + word.scoreAfterChinese
                    // 只有認得的詞才算連續英文，避免把不認得的字串拆成好幾段。
                    let afterEnglish = word.isKnown ? previous[habit][1].score - nextEnglish + word.score : -.infinity
                    let score = max(afterChinese, afterEnglish)
                    if score > steps[habit][1].score {
                        steps[habit][1] = Step(score: score, start: start, followsEnglish: afterEnglish > afterChinese)
                    }
                }
            }
            result.chinese.append(chinese)
            result.english.append(english)
            result.best.append(steps)
        }
        cache.store(result, for: key)
        return result
    }

    /// 指定英文範圍，其餘都當成中文時的最高分。
    private static func score(_ keys: [UInt8], _ lattice: Lattice, english: [Range<Int>], preceding: PrecedingEnglish) -> Double {
        habits.indices.map { score(keys, lattice, english: english, preceding: preceding, habit: $0) }.max() ?? -.infinity
    }

    private static func score(_ keys: [UInt8], _ lattice: Lattice, english: [Range<Int>], preceding: PrecedingEnglish,
                              habit: Int) -> Double {
        let end = keys.count
        var total = -habits[habit].prior
        var cursor = 0
        var afterEnglish = false
        for range in english + [end..<end] {
            guard range.lowerBound >= cursor, range.upperBound <= end else { return -.infinity }
            if cursor < range.lowerBound {
                var best = [0.0]
                for position in (cursor + 1)...range.lowerBound {
                    best.append(lattice.chinese[position].reduce(-.infinity) { value, edge in
                        edge.start < cursor ? value : max(value, best[edge.start - cursor] + edge.scores[habit])
                    })
                }
                if range.lowerBound == end {
                    for start in max(cursor, end - 3)..<end {
                        best[end - cursor] = max(best[end - cursor], best[start - cursor] + pending(keys[start..<end]))
                    }
                }
                total += best[range.lowerBound - cursor]
                afterEnglish = false
            }
            guard !range.isEmpty else { continue }
            let word = keys[range]
            let known = englishScore(word, preceding: preceding)
            // 前文分開寫的詞組，連在一起時不加分。
            var value = afterEnglish ? known.score - nextEnglish
                : (known.words == nil ? known.scoreAfterChinese : known.score) - toEnglish
            if range.upperBound == end { value = max(value, pendingEnglish(word)) }
            total += value
            cursor = range.upperBound
            afterEnglish = true
        }
        return total
    }

    private static func pending(_ keys: ArraySlice<UInt8>) -> Double {
        let scalars = keys.compactMap { symbols[Int($0)] }
        guard scalars.count == keys.count, !scalars.contains(where: isTone) else { return -.infinity }
        return syllablePrefixes.contains(string(scalars)) ? -pendingSyllable : -.infinity
    }

    private static func isLetter(_ key: UInt8) -> Bool { (97...122).contains(key) }

    private static func englishScore(_ keys: ArraySlice<UInt8>, preceding: PrecedingEnglish = .none)
        -> (score: Double, scoreAfterChinese: Double, isKnown: Bool, words: [Int]?) {
        let word = String(decoding: keys, as: UTF8.self)
        let unknown = -unknownWord - unknownLetter * Double(keys.count)
        let known = EnglishIMEEngine.mixedLogProbability(for: word).flatMap { $0 > unknown ? $0 : nil }
        let score = known ?? unknown
        // 接在另一個英文詞後面時不加分，避免把 wifi 拆成前文出現過的 wi 和 fi。
        guard let words = preceding.wordLengths(of: word), words.count == 1 || score < commonWord else {
            return (score, score, known != nil, nil)
        }
        return (score, max(score, -precedingWord), known != nil, words.count > 1 ? words : nil)
    }

    /// 句尾尚未打完的英文，含一個完整的詞接著下一個詞的開頭。
    private static func pendingEnglish(_ keys: ArraySlice<UInt8>) -> Double {
        guard keys.count >= 3, keys.allSatisfy(isLetter) else { return -.infinity }
        func canExtend(_ part: ArraySlice<UInt8>) -> Bool {
            EnglishIMEEngine.canExtendMixedEnglishToken(String(decoding: part, as: UTF8.self))
        }
        var best = canExtend(keys) ? -toEnglish - pendingWord : -Double.infinity
        for split in (keys.startIndex + 2)..<keys.endIndex {
            let word = englishScore(keys[..<split])
            guard word.isKnown, canExtend(keys[split...]),
                  keys.endIndex - split < 2 || !englishScore(keys[split...]).isKnown else { continue }
            best = max(best, word.score - toEnglish - nextEnglish - pendingNextWord)
        }
        return best
    }

    /// 中文詞或單字在各種聲調習慣下的分數。
    private static func chineseEdge(_ keys: ArraySlice<UInt8>) -> Edge? {
        guard let first = keys.first.flatMap({ symbols[Int($0)] }), !isTone(first) else { return nil }
        let scalars = keys.compactMap { symbols[Int($0)] }
        let base = string(scalars.filter { !isTone($0) })
        let hasTone = scalars.contains(where: isTone)
        var best = habits.map { _ in -Double.infinity }
        var words: [(syllables: Int, scores: [Double])] = []
        func offer(_ score: Double, omitted: Int, syllables: Int?) {
            let index = syllables.map { count in
                words.firstIndex { $0.syllables == count } ?? {
                    words.append((count, best.map { _ in -Double.infinity }))
                    return words.count - 1
                }()
            }
            for (habit, setting) in habits.enumerated() {
                let cost = omitted > 0 ? setting.firstOmission + setting.nextOmission * Double(omitted - 1) : 0
                let value = score - cost - (hasTone ? setting.typedTone : 0)
                best[habit] = max(best[habit], value)
                if let index { words[index].scores[habit] = max(words[index].scores[habit], value) }
            }
        }
        if let tones = syllables[base], keys.count - base.unicodeScalars.count <= 1 {
            // 聲調鍵只能在音節最後。空白鍵代表第一聲。
            let marker = keys.count > base.unicodeScalars.count ? keys.last : nil
            let explicit = marker.flatMap { symbols[Int($0)] }
            if marker == nil || marker == 32 || explicit.map(isTone) == true {
                for entry in tones {
                    if entry.tone == explicit { offer(entry.score - singleCharacter, omitted: 0, syllables: 1) }
                    else if marker == nil { offer(entry.score - singleCharacter, omitted: 1, syllables: 1) }
                }
            }
        }
        for entry in PersonalVocabularyStore.entries(reading: string(scalars)) {
            offer(log(personalCount) - logTotal, omitted: 0, syllables: entry.syllables.count)
        }
        for reading in lexicon.toneVariants(for: base) {
            guard let omitted = omittedTones(in: keys, reading: reading) else { continue }
            var counts: [Int: Double] = [:]
            weights[reading]?.forEach { surface, count in
                if surface.count > 1 { counts[surface.count, default: 0] += count + unseenCount }
            }
            offer(log(max(unseenCount, counts.values.reduce(0, +))) - logTotal, omitted: omitted, syllables: nil)
            for (length, count) in counts { offer(log(count) - logTotal, omitted: omitted, syllables: length) }
        }
        return best[0] > -.infinity ? Edge(start: keys.startIndex, scores: best, words: words) : nil
    }

    // MARK: - 音節切分

    /// 逐鍵輸入時，音節一律盡量接長，省略聲調的「之外」會變成一個音節 ㄓㄨㄞˋ。整段中文打完後，
    /// 以詞頻檢查一次。units 是目前每個音節的按鍵，另一種切法明顯較合理時傳回新的切法。
    static func syllables(in units: [String], preceding: PrecedingEnglish = .none) -> [String]? {
        let keys = Array(units.joined().utf8)
        guard keys.count >= 2, keys.allSatisfy({ $0 < 128 && (symbols[Int($0)] != nil || $0 == 32) }),
              units.contains(where: isDivisible) else { return nil }
        // 每個按鍵位置之前的音節數，不在音節交界的位置為 nil。
        var boundaries = [Int?](repeating: nil, count: keys.count + 1)
        var offset = 0
        for (index, unit) in units.enumerated() {
            boundaries[offset] = index
            offset += unit.utf8.count
        }
        boundaries[keys.count] = units.count
        func isCurrent(_ start: Int, _ end: Int, _ syllables: Int) -> Bool {
            guard let first = boundaries[start], let last = boundaries[end] else { return false }
            return last - first == syllables
        }

        let edges = lattice(for: keys, preceding: preceding).chinese
        var current = -Double.infinity
        var best = (score: -Double.infinity, words: [(range: Range<Int>, syllables: Int)]())
        for (habit, setting) in habits.enumerated() {
            var kept = [-setting.prior]
            var free: [(score: Double, start: Int, syllables: Int)] = [(-setting.prior, 0, 0)]
            for end in 1...keys.count {
                var keptBest = -Double.infinity
                var freeBest = (score: -Double.infinity, start: 0, syllables: 0)
                for edge in edges[end] {
                    for word in edge.words {
                        let score = word.scores[habit]
                        if isCurrent(edge.start, end, word.syllables) { keptBest = max(keptBest, kept[edge.start] + score) }
                        if free[edge.start].score + score > freeBest.score {
                            freeBest = (free[edge.start].score + score, edge.start, word.syllables)
                        }
                    }
                }
                kept.append(keptBest)
                free.append(freeBest)
            }
            current = max(current, kept[keys.count])
            guard free[keys.count].score > best.score else { continue }
            var words: [(range: Range<Int>, syllables: Int)] = []
            var end = keys.count
            while end > 0 {
                words.append((free[end].start..<end, free[end].syllables))
                end = free[end].start
            }
            best = (free[keys.count].score, words.reversed())
        }
        guard best.score > -.infinity, best.score >= current + syllableMargin else { return nil }
        var result: [String] = []
        for word in best.words {
            if isCurrent(word.range.lowerBound, word.range.upperBound, word.syllables) {
                result += units[boundaries[word.range.lowerBound]!..<boundaries[word.range.upperBound]!]
            } else if let split = split(keys[word.range], syllables: word.syllables) {
                result += split.map { String(decoding: $0, as: UTF8.self) }
            } else {
                return nil
            }
        }
        return result == units ? nil : result
    }

    // MARK: - 其他切法

    /// 傳回分數接近的切法，依分數排列，其中必有目前的切法。沒有其他切法，或目前的切法分數太低時傳回空陣列。
    static func alternatives(to current: [Unit], preceding: PrecedingEnglish = .none) -> [(units: [Unit], score: Double)] {
        let keys = Array(current.lazy.map(\.keys).joined().utf8)
        guard keys.count >= 2, keys.allSatisfy({ $0 < 128 && (symbols[Int($0)] != nil || $0 == 32) }) else { return [] }
        let lattice = lattice(for: keys, preceding: preceding)
        // 從每個位置到句尾的最高分，分別接在中文和英文之後。先排除不可能進入範圍的詞，再列出完整的切法。
        let unreachable = [-Double.infinity, -Double.infinity]
        var rest = Array(repeating: Array(repeating: unreachable, count: habits.count), count: keys.count + 1)
        rest[keys.count] = habits.map { _ in [0, 0] }
        for end in stride(from: keys.count, to: 0, by: -1) {
            for habit in habits.indices {
                for edge in lattice.chinese[end] {
                    let score = edge.scores[habit] + rest[end][habit][0]
                    rest[edge.start][habit][0] = max(rest[edge.start][habit][0], score)
                    rest[edge.start][habit][1] = max(rest[edge.start][habit][1], score)
                }
                for edge in lattice.english[end] {
                    let after = rest[end][habit][1]
                    rest[edge.start][habit][0] = max(rest[edge.start][habit][0], edge.scoreAfterChinese - toEnglish + after)
                    guard edge.isKnown else { continue }
                    rest[edge.start][habit][1] = max(rest[edge.start][habit][1], edge.score - nextEnglish + after)
                }
            }
        }
        let worst = habits.indices.map { rest[0][$0][0] - habits[$0].prior }.max()! - alternativeMargin
        guard worst > -.infinity else { return [] }

        // 每格以結束位置記錄，英文為負數。english 是分數中屬於英文的部分。
        typealias Path = (score: Double, english: Double, ends: [Int])
        var splits: [[Int]: [Int]] = [:]
        func ends(of range: Range<Int>, syllables: Int) -> [Int] {
            guard syllables > 1 else { return [range.upperBound] }
            let key = [range.lowerBound, range.upperBound, syllables]
            if let known = splits[key] { return known }
            var result: [Int] = []
            for syllable in split(keys[range], syllables: syllables) ?? [] {
                result.append((result.last ?? range.lowerBound) + syllable.count)
            }
            splits[key] = result
            return result
        }
        var found: [[Int]: Path] = [:]
        for (habit, setting) in habits.enumerated() {
            var paths: [[Path]] = [[(-setting.prior, 0, [])]]
            for end in 1...keys.count {
                var reached: [[Int]: Path] = [:]
                func extend(_ path: Path, _ score: Double, _ added: @autoclosure () -> [Int], isEnglish: Bool) {
                    guard path.score + score + rest[end][habit][isEnglish ? 1 : 0] >= worst else { return }
                    let added = added()
                    guard !added.isEmpty else { return }
                    let ends = path.ends + added
                    guard path.score + score > reached[ends]?.score ?? -.infinity else { return }
                    reached[ends] = (path.score + score, path.english + (isEnglish ? score : 0), ends)
                }
                for edge in lattice.chinese[end] {
                    for path in paths[edge.start] {
                        for word in edge.words {
                            extend(path, word.scores[habit], ends(of: edge.start..<end, syllables: word.syllables), isEnglish: false)
                        }
                    }
                }
                for edge in lattice.english[end] {
                    for path in paths[edge.start] {
                        let afterEnglish = path.ends.last ?? 0 < 0
                        guard edge.isKnown || !afterEnglish else { continue }
                        if afterEnglish {
                            extend(path, edge.score - nextEnglish, [-end], isEnglish: true)
                        } else {
                            var wordEnd = edge.start
                            extend(path, edge.scoreAfterChinese - toEnglish, edge.words?.map { length in
                                wordEnd += length
                                return -wordEnd
                            } ?? [-end], isEnglish: true)
                        }
                    }
                }
                paths.append(Array(reached.values.sorted { $0.score > $1.score }.prefix(2 * alternativeLimit)))
            }
            for path in paths[keys.count] where path.score > found[path.ends]?.score ?? -.infinity { found[path.ends] = path }
        }
        let ranked = found.values.sorted { ($0.score, $1.ends.count) > ($1.score, $0.ends.count) }.map { path in
            var start = 0
            return (units: path.ends.map { end -> Unit in
                defer { start = abs(end) }
                return Unit(keys: String(decoding: keys[start..<abs(end)], as: UTF8.self), isEnglish: end < 0)
            }, score: path.score - (1 - englishWeight) * path.english)
        }
        guard ranked.count > 1, let index = ranked.firstIndex(where: { $0.units == current }) else { return [] }
        return index < alternativeLimit ? Array(ranked.prefix(alternativeLimit))
            : ranked.prefix(alternativeLimit - 1) + [ranked[index]]
    }

    // MARK: - 共用

    /// 可以分成兩個音節的按鍵。多數句子沒有這種音節，不必檢查。
    private static func isDivisible(_ unit: String) -> Bool {
        let scalars = unit.utf8.compactMap { symbols[Int($0)] }.filter { !isTone($0) }
        return scalars.count >= 2 && (1..<scalars.count).contains {
            syllables[string(Array(scalars[..<$0]))] != nil && syllables[string(Array(scalars[$0...]))] != nil
        }
    }

    /// 依詞的每個字把按鍵分成音節，詞頻高的詞優先。
    private static func split(_ keys: ArraySlice<UInt8>, syllables count: Int) -> [ArraySlice<UInt8>]? {
        guard count > 1 else { return [keys] }
        let scalars = keys.compactMap { symbols[Int($0)] }
        var surfaces: [(surface: String, weight: Double)] = PersonalVocabularyStore.entries(reading: string(scalars))
            .map { ($0.surface, personalCount) }
        for reading in lexicon.toneVariants(for: string(scalars.filter { !isTone($0) }))
        where omittedTones(in: keys, reading: reading) != nil {
            weights[reading]?.forEach { surfaces.append(($0.key, $0.value)) }
        }
        func align(_ keys: ArraySlice<UInt8>, _ characters: ArraySlice<Character>) -> [ArraySlice<UInt8>]? {
            guard let character = characters.first else { return keys.isEmpty ? [] : nil }
            for length in stride(from: min(4, keys.count), through: 1, by: -1) {
                let syllable = keys.prefix(length)
                guard isReading(syllable, of: String(character)),
                      let rest = align(keys.dropFirst(length), characters.dropFirst()) else { continue }
                return [syllable] + rest
            }
            return nil
        }
        return surfaces.filter { $0.surface.count == count }.sorted { ($0.weight, $1.surface) > ($1.weight, $0.surface) }
            .lazy.compactMap { align(keys, Array($0.surface)[...]) }.first
    }

    private static func isReading(_ keys: ArraySlice<UInt8>, of character: String) -> Bool {
        let scalars = keys.compactMap { symbols[Int($0)] }
        let base = scalars.filter { !isTone($0) }
        // 聲調或空白鍵只能在音節最後。
        guard !base.isEmpty, keys.dropLast().allSatisfy({ symbols[Int($0)].map { !isTone($0) } == true }) else { return false }
        let tones = keys.count == base.count ? ["", "ˊ", "ˇ", "ˋ", "˙"] : [scalars.last.map(isTone) == true ? String(scalars.last!) : ""]
        return tones.contains { lexicon.commonCharacterMap[string(base) + $0]?.contains(character) == true }
    }

    /// 按鍵與完整讀音相符時，傳回省略的聲調數。已打的聲調必須一致。
    private static func omittedTones(in keys: ArraySlice<UInt8>, reading: String) -> Int? {
        var index = keys.startIndex
        var omitted = 0
        var afterTone = true
        func skipSpace() { if index < keys.endIndex, keys[index] == 32, !afterTone { index += 1 } }
        for scalar in reading.unicodeScalars {
            if isTone(scalar) {
                if index < keys.endIndex, let typed = symbols[Int(keys[index])], isTone(typed) {
                    guard typed == scalar else { return nil }
                    index += 1
                } else { omitted += 1 }
                afterTone = true
            } else {
                skipSpace()
                guard index < keys.endIndex, symbols[Int(keys[index])] == scalar else { return nil }
                index += 1
                afterTone = false
            }
        }
        skipSpace()
        return index == keys.endIndex ? omitted : nil
    }

    private static func string(_ scalars: [Unicode.Scalar]) -> String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return String(view)
    }
}
