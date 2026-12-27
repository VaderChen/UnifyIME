import Foundation

private struct EnglishLexiconEntry {
    let normalized: String
    let surface: String
    let weight: Int
}

private enum EnglishLexiconStore {
    // 同一筆詞條有兩個次序。依詞頻排列本體，以一份編號陣列按拼字排列。
    // 相同拼字與前綴必然相鄰，不必為每個前綴各建一張候選表。
    private struct Index {
        let entries: [EnglishLexiconEntry]
        let bySpelling: [Int]
        let longestSpelling: Int

        func lowerBound(_ key: String) -> Int {
            var low = 0
            var high = bySpelling.count
            while low < high {
                let middle = (low + high) >> 1
                if entries[bySpelling[middle]].normalized < key { low = middle + 1 }
                else { high = middle }
            }
            return low
        }

        func endOfExact(_ key: String, from start: Int) -> Int {
            var position = start
            while position < bySpelling.count && entries[bySpelling[position]].normalized == key {
                position += 1
            }
            return position
        }
    }

    private static let index = loadIndex()
    private static let recent = BoundedLRUCache<String, [Int]>(capacity: 512)
    static func entries() -> [EnglishLexiconEntry] { index.entries }

    private static func loadIndex() -> Index {
        var loadedEntries: [EnglishLexiconEntry] = []
        if let url = resourceURL(named: "english_words", ext: "tsv"),
           var text = try? String(contentsOf: url, encoding: .utf8) {
            // UTF-8 中定位前三個欄位。跳過例句與解釋，避免為每一列作字素切分。
            text.withUTF8 { bytes in
                var start = 0
                while start < bytes.count {
                    let end = bytes[start...].firstIndex { $0 == 10 || $0 == 13 } ?? bytes.count
                    let line = bytes[start..<end]
                    start = end + 1
                    guard let first = line.firstIndex(of: 9), first != line.startIndex,
                          let second = line[(first + 1)...].firstIndex(of: 9), second > first + 1,
                          let third = line[(second + 1)...].firstIndex(of: 9) else { continue }
                    let spelling = line[..<first]
                    let form = line[(first + 1)..<second]
                    let normalized = String(decoding: spelling, as: UTF8.self)
                    let surface = spelling.elementsEqual(form) ? normalized : String(decoding: form, as: UTF8.self)
                    let weight = Int(String(decoding: line[(second + 1)..<third], as: UTF8.self)) ?? 0
                    loadedEntries.append(EnglishLexiconEntry(normalized: normalized, surface: surface, weight: weight))
                }
            }
        }
        loadedEntries.sort { lhs, rhs in
            if lhs.weight != rhs.weight { return lhs.weight > rhs.weight }
            if lhs.normalized != rhs.normalized { return lhs.normalized < rhs.normalized }
            return lhs.surface < rhs.surface
        }
        // 穩定排序讓同一拼字的多個詞形保有原先的權重和大小寫順位。
        let bySpelling = loadedEntries.indices.sorted { loadedEntries[$0].normalized < loadedEntries[$1].normalized }
        return Index(entries: loadedEntries, bySpelling: bySpelling,
                     longestSpelling: loadedEntries.reduce(0) { max($0, $1.normalized.utf8.count) })
    }

    static func exactCandidates(for normalized: String) -> LazyMapSequence<ArraySlice<Int>, EnglishLexiconEntry> {
        let start = index.lowerBound(normalized)
        let end = index.endOfExact(normalized, from: start)
        return index.bySpelling[start..<end].lazy.map { index.entries[$0] }
    }

    static func prefixCandidates(for normalized: String) -> LazyMapSequence<[Int], EnglishLexiconEntry> {
        if let ids = recent.value(for: normalized) { return ids.lazy.map { index.entries[$0] } }
        let start = index.endOfExact(normalized, from: index.lowerBound(normalized))
        var end = start
        while !normalized.isEmpty, end < index.bySpelling.count,
              index.entries[index.bySpelling[end]].normalized.hasPrefix(normalized) { end += 1 }
        // 字典序用來定位，候選窗仍依原始全域順位取前 20 筆。
        let ids = Array(index.bySpelling[start..<end].sorted().prefix(20))
        recent.store(ids, for: normalized)
        return ids.lazy.map { index.entries[$0] }
    }

    static func hasExactCandidates(for normalized: String) -> Bool {
        let start = index.lowerBound(normalized)
        return start < index.bySpelling.count && index.entries[index.bySpelling[start]].normalized == normalized
    }

    static func canExtend(prefix normalized: String) -> Bool {
        // 中文按鍵常組成很長的字母串。比所有詞都長就不必查。
        guard normalized.utf8.count < index.longestSpelling else { return false }
        let start = index.endOfExact(normalized, from: index.lowerBound(normalized))
        return start < index.bySpelling.count && index.entries[index.bySpelling[start]].normalized.hasPrefix(normalized)
    }

    static func exactSurfaceMatches(for normalized: String, surface: String) -> Bool {
        exactCandidates(for: normalized).contains { $0.surface.caseInsensitiveCompare(surface) == .orderedSame }
    }

    fileprivate static func resourceURL(named name: String, ext: String) -> URL? {
        if let bundled = Bundle.main.url(forResource: name, withExtension: ext) {
            return bundled
        }

        let fm = FileManager.default
        let relativePath = "Resources/\(name).\(ext)"
        var candidates: [URL] = []

        if let executableURL = Bundle.main.executableURL {
            let macOSDir = executableURL.deletingLastPathComponent()
            let contentsDir = macOSDir.deletingLastPathComponent()
            candidates.append(contentsDir.appendingPathComponent(relativePath))
            candidates.append(macOSDir.appendingPathComponent("\(name).\(ext)"))
        }

        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        candidates.append(cwd.appendingPathComponent(relativePath))
        candidates.append(cwd.appendingPathComponent("src/englishIME/\(relativePath)"))

        var ancestor = cwd
        for _ in 0..<5 {
            candidates.append(ancestor.appendingPathComponent(relativePath))
            candidates.append(ancestor.appendingPathComponent("src/englishIME/\(relativePath)"))
            ancestor.deleteLastPathComponent()
        }

        for candidate in candidates where fm.fileExists(atPath: candidate.path) {
            return candidate
        }
        return nil
    }
}

/// 自動混打另用英語語料辨認連續拼字。獨立英文模式仍依使用者查詢的原詞庫選字。
private enum MixedEnglishUsage {
    private struct Source: Decodable {
        let format: Int
        let frequencies: [String: [String]]
    }
    private struct Index {
        var frequencies: [String: Int] = [:]
        var prefixes: Set<String> = []
    }
    private static let index: Index = {
        var result = Index()
        guard let url = EnglishLexiconStore.resourceURL(named: "mixed_english_usage", ext: "json"),
              let data = try? Data(contentsOf: url),
              let source = try? JSONDecoder().decode(Source.self, from: data), source.format == 1 else { return result }
        for (key, words) in source.frequencies {
            guard let frequency = Int(key) else { continue }
            for word in words {
                result.frequencies[word] = frequency
                var prefix = word
                // 已見過的前綴也已建好所有較短前綴，可在此停止。
                while prefix.utf8.count > 1 {
                    prefix.removeLast()
                    if !result.prefixes.insert(prefix).inserted { break }
                }
            }
        }
        return result
    }()

    /// 每十億詞出現次數的常用對數，乘以 100。
    static func frequency(for normalized: String) -> Int? { index.frequencies[normalized] }
    /// 沿用既有混打邊界分數的權重尺度。
    static func weight(for normalized: String) -> Int? {
        frequency(for: normalized).map { max(180, min(600, $0 + 180)) }
    }
    static func canExtend(_ normalized: String) -> Bool { index.prefixes.contains(normalized) }
}

/// 繁體中文文章裡夾用的英文詞，以出現的文章數計算。
private enum MixedEnglishContext {
    private static let index: (documents: [String: Int], total: Double) = {
        guard let url = EnglishLexiconStore.resourceURL(named: "mixed_english_context", ext: "tsv"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return ([:], 1) }
        var documents: [String: Int] = [:]
        for line in text.utf8.split(separator: 10) {
            guard let tab = line.firstIndex(of: 9),
                  let count = Int(String(decoding: line[line.index(after: tab)...], as: UTF8.self)) else { continue }
            documents[String(decoding: line[..<tab], as: UTF8.self)] = count
        }
        // 未滿三篇的列只用來認得連寫的名稱，不計入總數，其他詞的機率才不會因此降低。
        return (documents, Double(max(1, documents.values.reduce(0) { $1 < 3 ? $0 : $0 + $1 })))
    }()

    static func logProbability(for word: String) -> Double? {
        index.documents[word].map { log(Double($0) / index.total) }
    }
}

private func normalizeEnglishToken(_ token: String) -> String {
    var hasLetter = false
    var hasUppercase = false
    for byte in token.utf8 {
        switch byte {
        case 97...122:
            hasLetter = true
        case 65...90:
            hasLetter = true
            hasUppercase = true
        case 39, 45:
            continue
        case 128...255:
            // 非 ASCII 仍依原規則比對完整字素與 Unicode 小寫。
            let normalized = token.lowercased()
            guard normalized.allSatisfy({ $0.isLetter || $0 == "'" || $0 == "-" }),
                  normalized.contains(where: \.isLetter) else { return "" }
            return normalized
        default:
            return ""
        }
    }
    guard hasLetter else { return "" }
    return hasUppercase ? token.lowercased() : token
}

private func isViableEnglishReading(_ normalized: String) -> Bool {
    guard !normalized.isEmpty else { return false }
    if EnglishLexiconStore.hasExactCandidates(for: normalized) { return true }
    if EnglishLexiconStore.canExtend(prefix: normalized) { return true }
    if inflectionBase(for: normalized) != nil { return true }
    return false
}

private func isExactEnglishReading(_ normalized: String) -> Bool {
    guard !normalized.isEmpty else { return false }
    if EnglishLexiconStore.hasExactCandidates(for: normalized) { return true }
    if inflectionBase(for: normalized) != nil { return true }
    return false
}

private func inflectionBase(for normalized: String) -> String? {
    guard normalized.count > 1 else { return nil }
    if normalized.hasSuffix("s") {
        let base = String(normalized.dropLast())
        if EnglishLexiconStore.hasExactCandidates(for: base) {
            return base
        }
    }
    return nil
}

private func isExplicitEnglishBoundary(_ token: String) -> Bool {
    switch token {
    case "<space>", "<enter>", ".", ",", "!", "?":
        return true
    default:
        return false
    }
}

struct EnglishIMEEngine: CompositionLanguageBehavior {
    static func mixedSurface(for token: String, canonical: String) -> String {
        if canonical == token || canonical.caseInsensitiveCompare(token) == .orderedSame { return token }
        // 匯入別名可能與另一個常見拼字相同。只有別名證據較強時才自動展開。
        let normalized = normalizeEnglishToken(token)
        guard let usage = MixedEnglishUsage.weight(for: normalized) else { return canonical }
        let canonicalWeight = EnglishLexiconStore.exactCandidates(for: normalized)
            .first(where: { $0.surface == canonical })?.weight
        return canonicalWeight.map { usage > $0 } == true ? token : canonical
    }

    /// 只差大小寫、空格或標點時視為同一個拼字，例如 featureflag 和 feature flag。
    static func hasSameLetters(_ lhs: String, _ rhs: String) -> Bool {
        func letters(_ text: String) -> String { String(text.lowercased().filter { $0.isLetter || $0.isNumber }) }
        return letters(lhs) == letters(rhs)
    }

    static func mixedEnglishEvidence(for token: String) -> (surface: String, weight: Int)? {
        let normalized = normalizeEnglishToken(token)
        guard !normalized.isEmpty else { return nil }
        let usage = MixedEnglishUsage.weight(for: normalized)
        if let entry = EnglishLexiconStore.exactCandidates(for: normalized).first {
            // 明確別名可以展開，純大小寫差異保留使用者的拼字。
            if let usage, usage > entry.weight { return (token, usage) }
            let literal = entry.surface == token || entry.surface.caseInsensitiveCompare(token) == .orderedSame
            return (literal ? token : entry.surface, entry.weight)
        }
        return usage.map { (token, $0) }
    }

    static func canExtendMixedEnglishToken(_ token: String) -> Bool {
        let normalized = normalizeEnglishToken(token)
        guard !normalized.isEmpty else { return false }
        return EnglishLexiconStore.canExtend(prefix: normalized) || MixedEnglishUsage.canExtend(normalized)
    }

    /// 小寫英文字串在中英混打中的自然對數機率。繁中文章常用的英文詞比一般英文詞頻更可靠。
    /// 四個字母以上、只收錄在英文詞庫的詞視為罕用詞。
    static func mixedLogProbability(for token: String) -> Double? {
        let general = MixedEnglishUsage.frequency(for: token).map { (Double($0) / 100 - 9) * log(10) - 1.4 }
        if let context = MixedEnglishContext.logProbability(for: token) { return max(context - 0.7, general ?? context - 0.7) }
        if let general { return general }
        let isRareWord = token.utf8.count >= 4 && EnglishLexiconStore.exactCandidates(for: token).contains {
            $0.surface.caseInsensitiveCompare(token) == .orderedSame
        }
        return isRareWord ? -8 * log(10) - 1.4 : nil
    }

    static func mixedEnglishSupportsShortToken(_ token: String) -> Bool {
        let normalized = normalizeEnglishToken(token)
        return (2...3).contains(normalized.count) && MixedEnglishUsage.weight(for: normalized) != nil
    }

    static func bestLexiconEntry(for token: String) -> (surface: String, weight: Int)? {
        EnglishLexiconStore.exactCandidates(for: normalizeEnglishToken(token)).first.map { ($0.surface, $0.weight) }
    }

    static func exactSurfaceCandidates(for token: String) -> [String] {
        let normalized = normalizeEnglishToken(token)
        guard !normalized.isEmpty else { return [] }
        return Array(EnglishLexiconStore.exactCandidates(for: normalized).map(\.surface))
    }

    static func canExtendToken(_ token: String) -> Bool {
        let normalized = normalizeEnglishToken(token)
        guard !normalized.isEmpty else { return false }
        return EnglishLexiconStore.canExtend(prefix: normalized)
    }

    static func isExactWord(_ token: String) -> Bool {
        let normalized = normalizeEnglishToken(token)
        guard !normalized.isEmpty else { return false }
        if EnglishLexiconStore.exactSurfaceMatches(for: normalized, surface: token) {
            return true
        }
        return inflectionBase(for: normalized) != nil
    }

    func feed(token: String, state: inout UnifiedCompositionState) {
        switch token {
        case "<esc>":
            state = UnifiedCompositionState()
            return
        case "<backspace>", "<delete>":
            if !state.rawReadingSymbols.isEmpty {
                _ = state.rawReadingSymbols.popLast()
            } else if !state.currentReading.isEmpty {
                state.currentReading.removeLast()
            } else if !state.readings.isEmpty {
                _ = state.readings.popLast()
            }
            state.selectedCandidateIndex = 0
            state.compositionCursorIndex = state.readings.count
            return
        case "<left>":
            guard state.currentReading.isEmpty, !state.readings.isEmpty else { return }
            state.compositionCursorIndex = max(0, state.currentCompositionCursorIndex() - 1)
            state.selectedCandidateIndex = 0
            return
        case "<right>":
            guard state.currentReading.isEmpty, !state.readings.isEmpty else { return }
            state.compositionCursorIndex = min(state.readings.count, state.currentCompositionCursorIndex() + 1)
            state.selectedCandidateIndex = 0
            return
        case "<up>":
            let candidates = activeCandidates(for: state)
            guard !candidates.isEmpty else { return }
            state.selectedCandidateIndex = state.selectedCandidateIndex > 0 ? (state.selectedCandidateIndex - 1) : (candidates.count - 1)
            return
        case "<down>":
            let candidates = activeCandidates(for: state)
            guard !candidates.isEmpty else { return }
            state.selectedCandidateIndex = (state.selectedCandidateIndex + 1) % candidates.count
            return
        case "<space>", "<enter>":
            materializePendingWord(state: &state, on: token)
            return
        default:
            break
        }

        let normalized = normalizeEnglishToken(token)
        guard !normalized.isEmpty else {
            materializePendingWord(state: &state, on: token)
            return
        }
        let existingBuffer = state.currentReading + state.rawReadingSymbols.joined()
        let prospective = existingBuffer + normalized
        if state.currentReading.isEmpty, state.currentCompositionCursorIndex() < state.readings.count {
            state.trailingReadings = Array(state.readings.suffix(from: state.currentCompositionCursorIndex()))
            state.readings = Array(state.readings.prefix(state.currentCompositionCursorIndex()))
        }
        if isViableEnglishReading(prospective) {
            state.currentReading = prospective
            state.rawReadingSymbols = []
        } else if isExactEnglishReading(state.currentReading) {
            state.rawReadingSymbols.append(normalized)
        } else if isViableEnglishReading(normalized) {
            resetPendingWord(state: &state)
            state.currentReading = normalized
        } else {
            resetPendingWord(state: &state)
            return
        }
        state.compositionCursorIndex = state.readings.count
        state.selectedCandidateIndex = 0
    }

    func predict(_ state: UnifiedCompositionState) -> UnifiedCompositionPrediction {
        let baseSegments = baseSegments(for: state)
        let presentation = CompositionPresentationBuilder.build(
            baseSegments: baseSegments,
            totalReadings: state.allReadings.count + (state.currentReading.isEmpty ? 0 : 1),
            insertionIndex: state.currentCompositionCursorIndex() + (state.currentReading.isEmpty ? 0 : 1),
            selectedCandidateIndex: state.selectedCandidateIndex,
            visibleCandidateLimit: 20
        ) { focus, _ in
            guard let focus else { return [] }
            return resolveCandidates(for: focus.reading).map {
                CandidateEntry(
                    text: $0,
                    languageID: "en",
                    replacementKey: CompositionSegmentKey(start: focus.start, length: focus.length, reading: focus.reading)
                )
            }
        }
        return UnifiedCompositionPrediction(
            presentation: presentation
        )
    }

    func resolveCandidates(for reading: String) -> [String] {
        let normalized = normalizeEnglishToken(reading)
        guard !normalized.isEmpty else { return [] }

        var merged: [String] = []
        var seen = Set<String>()

        for entry in EnglishLexiconStore.exactCandidates(for: normalized) {
            if seen.insert(entry.surface).inserted {
                merged.append(entry.surface)
            }
        }

        for entry in EnglishLexiconStore.prefixCandidates(for: normalized) {
            if seen.insert(entry.surface).inserted {
                merged.append(entry.surface)
            }
        }
        if merged.isEmpty, inflectionBase(for: normalized) != nil {
            merged.append(normalized)
        }
        return merged
    }

    func resolveWalk(_ readings: [String]) -> [ComposedSegment] {
        let raw = readings.joined()
        let normalized = normalizeEnglishToken(raw)
        guard !normalized.isEmpty else { return [] }
        let value = resolveCandidates(for: normalized).first ?? normalized
        return [
            ComposedSegment(
                languageID: "en",
                reading: normalized,
                value: value,
                start: 0,
                length: readings.count,
                rawLength: normalized.count
            )
        ]
    }

    func resolveCommittedText(allReadings: [String]) -> String {
        let normalized = normalizeEnglishToken(allReadings.joined())
        guard !normalized.isEmpty else { return "" }
        return resolveCandidates(for: normalized).first ?? normalized
    }

    func splitReadingIntoSyllables(_ reading: String) -> [String] {
        let normalized = normalizeEnglishToken(reading)
        return normalized.isEmpty ? [] : [normalized]
    }

    func rankCandidates(
        _ candidates: [String],
        allReadings: [String],
        combinedReading: String,
        spanLength: Int,
        precedingValues: [String],
        followingReadings: [String],
        focusedReading: String
    ) -> [String] {
        let normalized = normalizeEnglishToken(focusedReading.isEmpty ? combinedReading : focusedReading)
        let priority = resolveCandidates(for: normalized)
        let priorityMap = Dictionary(uniqueKeysWithValues: priority.enumerated().map { ($1, $0) })
        return candidates.sorted { lhs, rhs in
            let left = priorityMap[lhs] ?? Int.max
            let right = priorityMap[rhs] ?? Int.max
            if left != right { return left < right }
            return lhs < rhs
        }
    }

    func buildReverseLexicon() -> [String: [String]] {
        let entries = EnglishLexiconStore.entries()
        var result: [String: [String]] = [:]
        for entry in entries {
            if !(result[entry.surface]?.contains(entry.normalized) ?? false) {
                result[entry.surface, default: []].append(entry.normalized)
            }
        }
        return result
    }

    func reverseReadings(for sentence: String, reverseMap: [String: [String]]) -> [String]? {
        let normalized = normalizeEnglishToken(sentence)
        guard !normalized.isEmpty else { return nil }
        if let values = reverseMap[sentence], let first = values.first {
            return [first]
        }
        if !isViableEnglishReading(normalized) {
            return nil
        }
        return [normalized]
    }

    func simulateIncrementalInput(readings: [String]) -> String {
        resolveCommittedText(allReadings: readings)
    }

    func keySequence(for readings: [String]) -> String {
        normalizeEnglishToken(readings.joined())
    }

    private func activeCandidates(for state: UnifiedCompositionState) -> [String] {
        if !state.currentReading.isEmpty {
            return resolveCandidates(for: state.currentReading)
        }
        guard let last = state.readings.last else { return [] }
        return resolveCandidates(for: last)
    }

    private func finalizeCurrentWord(state: inout UnifiedCompositionState) {
        guard !state.currentReading.isEmpty else { return }
        state.readings.append(state.currentReading)
        if !state.trailingReadings.isEmpty {
            state.readings.append(contentsOf: state.trailingReadings)
            state.trailingReadings = []
        }
        state.currentReading = ""
        state.compositionCursorIndex = state.readings.count
        state.selectedCandidateIndex = 0
    }

    private func materializePendingWord(state: inout UnifiedCompositionState, on token: String) {
        guard !state.currentReading.isEmpty || !state.rawReadingSymbols.isEmpty else { return }
        if isExactEnglishReading(state.currentReading),
           (!state.rawReadingSymbols.isEmpty || isExplicitEnglishBoundary(token)) {
            finalizeCurrentWord(state: &state)
        } else {
            resetPendingWord(state: &state)
        }
    }

    private func resetPendingWord(state: inout UnifiedCompositionState) {
        state.currentReading = ""
        state.rawReadingSymbols = []
        if !state.trailingReadings.isEmpty {
            state.readings.append(contentsOf: state.trailingReadings)
            state.trailingReadings = []
        }
        state.compositionCursorIndex = state.readings.count
        state.selectedCandidateIndex = 0
    }

    private func baseSegments(for state: UnifiedCompositionState) -> [ComposedSegment] {
        var segments: [ComposedSegment] = []
        for (index, reading) in state.readings.enumerated() {
            let value = resolveCandidates(for: reading).first ?? reading
            segments.append(
                ComposedSegment(languageID: "en", reading: reading, value: value, start: index, length: 1, rawLength: reading.count)
            )
        }
        if !state.currentReading.isEmpty {
            guard isViableEnglishReading(state.currentReading) else { return segments }
            segments.append(
                ComposedSegment(
                    languageID: "en",
                    reading: state.currentReading,
                    value: state.currentReading,
                    start: state.readings.count,
                    length: 1,
                    rawLength: state.currentReading.count
                )
            )
        }
        return segments
    }
}
