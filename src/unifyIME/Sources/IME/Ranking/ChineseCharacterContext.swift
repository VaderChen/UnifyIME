import Foundation

/// 固定長度的繁中條件機率表，候選和合法讀音完全由詞庫提供。
enum ChineseCharacterContext {
    private static let limit = 0xA000
    private static let boundary: UInt64 = 1
    private static let phraseWeights = LexiconStore.loadPhraseContextStats().readingSurfaceWeights
    private static let table: Data? = {
        guard let url = LexiconStore.resourceURL(named: "usage_ngrams", ext: "bin"),
              let data = try? Data(contentsOf: url, options: .mappedIfSafe),
              data.count >= 16, data.starts(with: "UTWGRAM2".utf8) else { return nil }
        return data
    }()

    private struct Step {
        let segment: ComposedSegment?
        let cost: Int
        let history: UInt64
        let previous: Int
        let singles: Int
    }

    private struct Entries {
        let lower: Int
        let upper: Int
        let penalty: Int
        static let none = Entries(lower: 0, upper: 0, penalty: 0)
    }

    private struct Prefix {
        let first, second, third: Entries
    }

    private struct Index {
        let bytes: UnsafeRawBufferPointer
        let groups: Int
        let rows: Int
        private let indexStart = 16 + limit
        private let masks: Int
        private let rowStart: Int

        init?(_ bytes: UnsafeRawBufferPointer) {
            self.bytes = bytes
            groups = Int(UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: 8, as: UInt32.self)))
            rows = Int(UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: 12, as: UInt32.self)))
            masks = indexStart + (groups + limit + 1) * 4
            rowStart = masks + ((rows + 63) / 64) * 12
            guard groups <= rows, rows > 0, bytes.count == rowStart + rows * 3 else { return nil }
        }

        private func entries(_ id: Int) -> Entries {
            let offset = indexStart + id * 4
            let start = Int(UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self)))
            let end = Int(UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self)))
            guard end >> 8 <= rows else { return .none }
            return Entries(lower: start >> 8, upper: end >> 8, penalty: start & 255)
        }

        // 利用較短詞組的列號定位下一層，毋須把數百萬筆前文放入雜湊表。
        private func next(_ row: Int?) -> Entries {
            guard let row else { return .none }
            let block = masks + (row >> 6) * 12
            let bits = UInt64(littleEndian: bytes.loadUnaligned(fromByteOffset: block + 4, as: UInt64.self))
            let bit = UInt64(1) << (row & 63)
            guard bits & bit != 0 else { return .none }
            let base = UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: block, as: UInt32.self))
            let id = Int(base) + (bits & (bit - 1)).nonzeroBitCount
            return id < groups ? entries(limit + id) : .none
        }

        func prefix(_ history: UInt64) -> Prefix {
            let last = UInt16(truncatingIfNeeded: history)
            let first = entries(Int(last))
            guard history > 0xffff else { return Prefix(first: first, second: .none, third: .none) }
            let middle = UInt16(truncatingIfNeeded: history >> 16)
            let second = next(find(last, in: entries(Int(middle))))
            guard history > 0xffffffff else { return Prefix(first: first, second: second, third: .none) }
            let oldest = Int(history >> 32)
            let previous = next(find(middle, in: entries(oldest)))
            let third = next(find(last, in: previous))
            return Prefix(first: first, second: second, third: third)
        }

        private func find(_ symbol: UInt16, in entries: Entries) -> Int? {
            var lower = entries.lower
            var upper = entries.upper
            while lower < upper {
                let mid = (lower + upper) / 2
                let offset = rowStart + mid * 3
                let value = UInt16(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self))
                if symbol == value { return mid }
                if symbol < value { upper = mid } else { lower = mid + 1 }
            }
            return nil
        }
        private func value(_ row: Int) -> Int { Int(bytes[rowStart + row * 3 + 2]) }

        // 僅比較實際改動處被觀測到的最長連續字串。未見的長串退回單字後，
        // 不應靠多個常見字的分數壓過原有整詞。
        func longestObservation(_ text: [UInt16], differingFrom other: [UInt16], in window: Range<Int>) -> Int {
            var history: UInt64 = 0
            var lastChange = window.lowerBound - 4
            var longest = 0
            for i in window {
                if text[i] != other[i] { lastChange = i }
                if i >= window.lowerBound + 2 && i - lastChange < 4 {
                    let context = prefix(history)
                    if i >= window.lowerBound + 3, find(text[i], in: context.third) != nil { return 4 }
                    if longest == 0, i - lastChange < 3, find(text[i], in: context.second) != nil { longest = 3 }
                }
                history = (history << 16 | UInt64(text[i])) & 0xffffffffffff
            }
            return longest
        }

        // 最長匹配優先。只在該前文找不到後繼字時加上退回較短前文的成本。
        func cost(_ symbol: UInt16, after prefix: Prefix) -> Int {
            if let score = find(symbol, in: prefix.third) { return value(score) }
            let third = prefix.third.penalty
            if let score = find(symbol, in: prefix.second) { return third + value(score) }
            let second = third + prefix.second.penalty
            if let score = find(symbol, in: prefix.first) { return second + value(score) }
            return second + prefix.first.penalty + Int(bytes[16 + Int(symbol)])
        }
    }

    /// 單字在語料中的自然對數機率。
    static func frequency(of character: String) -> Double? {
        guard let symbol = character.utf16.first, character.utf16.count == 1, 0x3400...0x9fff ~= symbol,
              let table else { return nil }
        // 表格以每 0.1 個自然對數為一單位。
        return -Double(table[table.startIndex + 16 + Int(symbol)]) / 10
    }

    static func preferred(_ proposal: [ComposedSegment], over original: [ComposedSegment]) -> [ComposedSegment] {
        guard proposal != original, let table else { return original }
        let before = original.flatMap { $0.value.utf16 }
        let after = proposal.flatMap { $0.value.utf16 }
        guard before.count == after.count, before != after,
              before.allSatisfy({ 0x3400...0x9fff ~= $0 }),
              after.allSatisfy({ 0x3400...0x9fff ~= $0 }) else { return original }
        return table.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            guard let index = Index(bytes) else { return original }
            var result: [ComposedSegment] = []
            result.reserveCapacity(original.count)
            var start = 0, old = 0, new = 0
            while start < before.count {
                // 只在兩條詞路徑都切得開的位置分段。若詞界兩側都在改字，
                // 視為連續改動一起判斷，避免拆散同一個搭配。
                let oldStart = old, newStart = new
                var end = start
                var locked = false
                repeat {
                    if old < original.count, original[old].start == end {
                        let segment = original[old]
                        guard segment.length > 0, segment.value.utf16.count == segment.length else { return original }
                        locked = locked || segment.confirmation != .inferred
                        old += 1
                    }
                    if new < proposal.count, proposal[new].start == end {
                        let segment = proposal[new]
                        guard segment.length > 0, segment.value.utf16.count == segment.length else { return original }
                        locked = locked || segment.confirmation != .inferred
                        new += 1
                    }
                    guard old > oldStart, new > newStart else { return original }
                    let oldEnd = original[old - 1].start + original[old - 1].length
                    let newEnd = proposal[new - 1].start + proposal[new - 1].length
                    let next = min(oldEnd, newEnd)
                    guard next > end, next <= before.count else { return original }
                    end = next
                    if oldEnd == newEnd, end == before.count || before[end - 1] == after[end - 1] || before[end] == after[end] {
                        break
                    }
                } while end < before.count
                var accept = false
                if !locked, before[start..<end] != after[start..<end] {
                    // 只延伸至兩側未改動的字，其他改動不能替這一段提供證據。
                    var left = start, right = end
                    while left > 0 && start - left < 3 && before[left - 1] == after[left - 1] { left -= 1 }
                    while right < before.count && right - end < 3 && before[right] == after[right] { right += 1 }
                    let window = left..<right
                    let support = index.longestObservation(after, differingFrom: before, in: window)
                    accept = support > 0 && support > index.longestObservation(before, differingFrom: after, in: window)
                }
                result.append(contentsOf: accept ? proposal[newStart..<new] : original[oldStart..<old])
                start = end
            }
            return old == original.count && new == proposal.count ? result : original
        }
    }

    static func decode(_ tokens: [InputToken], walker: ReadingWalker) -> [ComposedSegment]? {
        // 短輸入沿用原本的分詞與補調。能形成兩個完整四字視窗時才走整句評分。
        guard (8...96).contains(tokens.count), walker.languageID == "zh-Hant",
              walker.pathRanker is HeuristicCandidateRanker,
              (walker.ranker as? CoreMLCandidateRanker)?.isModelLoaded == false,
              CommitModel.shared == nil, let table else { return nil }
        return table.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            guard let index = Index(bytes) else { return nil }
            return decode(tokens, lexicon: walker.lexicon, index: index)
        }
    }

    private static func decode(_ tokens: [InputToken], lexicon: LexiconStore, index: Index) -> [ComposedSegment]? {
        // 每個音節邊界只保留不同末三字的四條最佳路徑。
        let width = 4
        var states = [Step(segment: nil, cost: 0, history: boundary, previous: 0, singles: 0)]
        var beams = Array(repeating: [Int](), count: tokens.count + 1)
        var anchored = Array(repeating: Int.max, count: tokens.count + 1)
        beams[0].append(0)
        states.reserveCapacity(tokens.count * width + 1)
        for start in tokens.indices {
            guard !beams[start].isEmpty else { continue }
            let current = beams[start].map { ($0, index.prefix(states[$0].history)) }
            var reading = ""
            for end in (start + 1)...min(start + 8, tokens.count) {
                reading += tokens[end - 1].rawValue
                let length = end - start
                // 省略聲調的選字紀錄可能沒有對應的精確詞條，須在查詞前檢查。
                guard PersonalVocabularyStore.entries(reading: reading).isEmpty,
                      !UserFrequencyStore.hasSelections(languageID: "zh-Hant", reading: reading)
                      else { return nil }
                let matches = lexicon.compositionCandidates(reading: reading, syllableCount: length)
                guard !matches.isEmpty else { continue }
                let weights = length > 1 ? phraseWeights[reading] : nil
                let best = weights?[matches[0]] ?? 0
                for (rank, word) in matches.enumerated() {
                    let symbols = word.utf16
                    guard symbols.count == length, symbols.allSatisfy({ 0x3400...0x9fff ~= $0 }) else { continue }
                    // 與機率表同用十倍負對數成本，單字依來源順位，整詞依精確讀音詞頻。
                    let prior: Int
                    if length == 1 {
                        prior = Int((11 * log1p(Double(rank))).rounded())
                    } else {
                        let observed = log1p(weights?[word] ?? 0)
                        let relative = max(0, log1p(best) - observed)
                        let evidence = min(50, Int((8 * observed).rounded()))
                        prior = 12 - evidence + min(45, Int((6 * relative).rounded()))
                        // 精確讀音只有一個整詞且詞頻已達加分上限，保留詞界。
                        // 仍允許重疊的其他完整詞參與競爭，不讓零散單字拼成未收錄的同音詞。
                        if evidence == 50, matches.count == 1 {
                            anchored[end] = min(anchored[end], length)
                        }
                    }
                    for (previous, context) in current {
                        let state = states[previous]
                        let singles = length == 1 ? state.singles + 1 : 0
                        if singles >= anchored[end] { continue }
                        var history = state.history
                        var cost = state.cost + prior
                        var prefix = context
                        for (offset, symbol) in symbols.enumerated() {
                            if offset > 0 { prefix = index.prefix(history) }
                            cost += index.cost(symbol, after: prefix)
                            history = (history << 16 | UInt64(symbol)) & 0xffffffffffff
                        }
                        // 句界成本非負，已落後的分支不必額外查表。
                        let cutoff = beams[end].count == width ? states[beams[end][width - 1]].cost : Int.max
                        if cost >= cutoff { continue }
                        if end == tokens.count {
                            cost += index.cost(UInt16(boundary), after: index.prefix(history))
                            if cost >= cutoff { continue }
                        }
                        let old = beams[end].firstIndex { states[$0].history == history }
                        if let old, states[beams[end][old]].cost <= cost { continue }
                        let segment = ComposedSegment(languageID: "zh-Hant", reading: reading, value: word,
                                                      start: start, length: length)
                        let step = Step(segment: segment, cost: cost, history: history, previous: previous, singles: singles)
                        // 終點尚未展開，任何後續路徑都還沒有引用這個被淘汰的狀態。
                        let next: Int
                        if let old {
                            next = beams[end].remove(at: old)
                            states[next] = step
                        } else if beams[end].count == width {
                            next = beams[end].removeLast()
                            states[next] = step
                        } else {
                            next = states.count
                            states.append(step)
                        }
                        let at = beams[end].firstIndex { states[$0].cost > cost } ?? beams[end].count
                        beams[end].insert(next, at: at)
                    }
                }
            }
        }
        guard var winner = beams[tokens.count].first else { return nil }
        var result: [ComposedSegment] = []
        while let segment = states[winner].segment {
            // 鍵位覆蓋率使用完整注音長度，僅為勝出路徑計算字元數。
            result.append(ComposedSegment(languageID: segment.languageID, reading: segment.reading,
                value: segment.value, start: segment.start, length: segment.length,
                rawLength: max(1, segment.reading.count)))
            winner = states[winner].previous
        }
        return result.reversed()
    }
}
