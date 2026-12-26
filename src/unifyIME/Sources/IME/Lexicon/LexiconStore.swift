import Foundation

struct LexiconStore {
    private static let source = LexiconStorage()

    struct ReadingWeights: Sequence {
        typealias Element = (key: String, value: Double)
        let id: Int
        var maximumSurfaceLength: Int { Int(source.readings[id].bestLength) }

        struct Iterator: IteratorProtocol {
            var index: Int32
            mutating func next() -> Element? {
                guard index >= 0 else { return nil }
                let entry = source.entries[Int(index)]
                index = entry.next
                return (entry.surface, entry.weight)
            }
        }
        func makeIterator() -> Iterator { Iterator(index: source.readings[id].phrase) }
        subscript(phrase: String) -> Double? { first { $0.key == phrase }?.value }
        var keys: [String] { map(\.key) }
    }

    struct ReadingTable {
        var indices: Range<Int> { 0..<source.phraseCount }
        var keys: [String] { indices.map { source.key(at: $0) } }
        subscript(reading: String) -> ReadingWeights? {
            guard let id = source.id(for: reading), id < source.phraseCount else { return nil }
            return ReadingWeights(id: id)
        }
    }

    struct PhraseContextStats {
        struct SurfaceWeights {
            var count: Int { source.surfaceCount }
            subscript(surface: String) -> Double? { source.weight(for: surface) }
            func forEach(_ visit: (String, Double) -> Void) {
                for index in source.surfaceEntries where index >= 0 {
                    let entry = source.entries[Int(index)]
                    visit(entry.surface, entry.weight)
                }
            }
        }
        let surfaceWeights = SurfaceWeights()
        let readingSurfaceWeights = ReadingTable()

        struct ReadingMetric {
            let field: KeyPath<LexiconStorage.Reading, Int32>
            subscript(reading: String) -> Int? {
                guard let id = source.id(for: reading), id < source.phraseCount else { return nil }
                return Int(source.readings[id][keyPath: field])
            }
        }
        var readingCandidateCounts: ReadingMetric { ReadingMetric(field: \.sourceCount) }
        var readingBestLengths: ReadingMetric { ReadingMetric(field: \.bestLength) }

        // 已發布模型與訓練器對已收錄詞採用最低權重 1，規則分詞使用原始權重。
        func modelLogWeight(for surface: String) -> Double {
            guard let weight = surfaceWeights[surface] else { return 0 }
            return log1p(max(1, weight)) / 10
        }
    }

    // 只在查詢命中時取出候選，並保留各實例自己的覆寫順位。
    struct CandidateMap {
        let phrases: Bool
        var overrides = [String: [String]]()

        private func head(_ id: Int) -> Int32 {
            phrases ? source.readings[id].phrase : source.readings[id].common
        }

        var count: Int {
            let base = phrases ? source.phraseCount : source.commonCount
            return overrides.keys.reduce(base) { n, key in
                n + ((source.id(for: key).map(head) ?? -1) < 0 ? 1 : 0)
            }
        }

        var keys: [String] {
            var result: [String] = []
            result.reserveCapacity(count)
            for id in source.readings.indices where head(id) >= 0 { result.append(source.key(at: id)) }
            for key in overrides.keys where (source.id(for: key).map(head) ?? -1) < 0 { result.append(key) }
            return result
        }

        subscript(reading: String) -> [String]? {
            if let values = overrides[reading] { return values }
            guard let id = source.id(for: reading) else { return nil }
            return source.candidates(start: head(id))
        }
    }

    func forEachSingleCharacter(_ visit: (String, String) -> Void) {
        Self.source.forEachSingleCharacter(visit)
        for (reading, values) in overrideCharacterMap {
            for value in values where value.count == 1 && Self.isDisplayableCandidate(value) {
                visit(reading, value)
            }
        }
    }

    private static func isToneMark(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar {
        case "ˇ", "ˋ", "ˊ", "˙": return true
        default: return false
        }
    }
    private static let allowedCandidatePunctuation = CharacterSet(charactersIn: "，。、！？：；（）「」『』《》〈〉—…．·")
    // 資源在程序生命週期內不變，共用底層資料；覆寫與查詢快取仍屬於各實例。
    private static let sourceCommonCharacterMap = CandidateMap(phrases: false)
    private static let sourcePhraseCandidateMap = CandidateMap(phrases: true)
    private static let sourceReadingPrefixes = loadReadingPrefixes()
    private static let sourceCharacterReadings: [Character: Set<String>] = {
        var result: [Character: Set<String>] = [:]
        source.forEachSingleCharacter { reading, value in
            result[value.first!, default: []].insert(reading)
        }
        return result
    }()
    /// 不同覆寫表不可共用讀音查詢結果。
    private let candidateCache = BoundedLRUCache<String, [String]>(capacity: 512)
    private struct CompositionReading: Hashable {
        let reading: String
        let syllableCount: Int
    }
    private let compositionCache = BoundedLRUCache<CompositionReading, [String]>(capacity: 512)

    struct CompositionMatch {
        let surface: String
        let reading: String
        let inferredToneCount: Int
    }

    private let additionalToneVariants: [String: [String]]
    let overrideCharacterMap: [String: [String]]
    let phraseCandidateMap: CandidateMap
    let commonCharacterMap: CandidateMap
    // 分詞只查完整讀音。需要前綴查詢時才建立共用表，覆寫項目另存以免複製整份表。
    private let additionalReadingPrefixes: Set<String>
    var readingPrefixes: Set<String> {
        additionalReadingPrefixes.isEmpty ? Self.sourceReadingPrefixes : Self.sourceReadingPrefixes.union(additionalReadingPrefixes)
    }

    static func resourceURL(named name: String, ext: String) -> URL? {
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
        candidates.append(cwd.appendingPathComponent("src/unifyIME/\(relativePath)"))
        candidates.append(cwd.appendingPathComponent("fastChIME/\(relativePath)"))

        var ancestor = cwd
        for _ in 0..<5 {
            candidates.append(ancestor.appendingPathComponent(relativePath))
            candidates.append(ancestor.appendingPathComponent("fastChIME/\(relativePath)"))
            ancestor.deleteLastPathComponent()
        }

        for candidate in candidates {
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        return nil
    }

    init(overrideCharacterMap: [String: [String]]) {
        // 建構時完成共用詞庫初始化，避免把第一次載入延遲轉移到按鍵查詢。
        _ = Self.source
        phraseCandidateMap = Self.sourcePhraseCandidateMap
        let sourceCommon = Self.sourceCommonCharacterMap
        self.overrideCharacterMap = Self.validatedOverrides(overrideCharacterMap,
            common: sourceCommon, phrases: phraseCandidateMap)
        // 通過驗證後才合併，反查、前綴與中英辨識也只會看到合法配對。
        var common = sourceCommon
        var prefixes = Set<String>()
        var variants: [String: [String]] = [:]
        for (key, values) in self.overrideCharacterMap {
            let existing = sourceCommon[key]
            common.overrides[key] = values + (existing ?? []).filter { !values.contains($0) }
            let id = Self.source.id(for: key)
            if id == nil { Self.insertProperPrefixes(of: key, into: &prefixes) }
            if id.map({ Self.source.readings[$0].allowsCompletion }) != true,
               values.contains(where: {
                   (2...8).contains($0.count) && $0.unicodeScalars.allSatisfy(HanCharacter.contains)
               }) {
                variants[Self.baseReading(key), default: []].append(key)
            }
        }
        commonCharacterMap = common
        additionalReadingPrefixes = prefixes
        additionalToneVariants = variants
    }

    func resolveCandidates(for buffer: String) -> [String] {
        if let cached = candidateCache.value(for: buffer) {
            return PersonalVocabularyStore.candidates(reading: buffer, base: cached)
        }

        var merged: [String] = []
        var seen = Set<String>()
        appendCandidates(forReading: buffer, into: &merged, seen: &seen)
        // 沒有調號代表第一聲，不代表可跨調或以鄰鍵補字。
        // 未完成音節由組字狀態處理，不能污染精確讀音查詢。
        let filtered = merged.filter(Self.isDisplayableCandidate(_:))
        var resolved = filtered.isEmpty ? (merged.isEmpty ? [buffer] : merged) : filtered
        if isSingleSyllableReading(buffer) {
            let singles = resolved.filter { $0.count == 1 }
            let longer = resolved.filter { $0.count > 1 }
            if !singles.isEmpty {
                resolved = singles + longer
            }
        }
        candidateCache.store(resolved, for: buffer)
        return PersonalVocabularyStore.candidates(reading: buffer, base: resolved)
    }

    /// 多音節分詞只接受精確來源詞條，但不限定來源必須是 phrase_map。
    func compositionCandidates(reading: String, syllableCount: Int) -> [String] {
        guard syllableCount > 0 else { return [] }
        if syllableCount == 1 {
            return resolveCandidates(for: reading).filter { $0.count == 1 }
        }
        let key = CompositionReading(reading: reading, syllableCount: syllableCount)
        let base: [String]
        if let cached = compositionCache.value(for: key) {
            base = cached
        } else {
            var candidates: [String] = []
            var seen = Set<String>()
            appendCandidates(forReading: reading, into: &candidates, seen: &seen)
            base = candidates.filter { $0.count == syllableCount && Self.isDisplayableCandidate($0) }
            compositionCache.store(base, for: key)
        }
        // 快取只保存固定詞庫，剛加入的個人詞彙立即參與相同讀音的組字。
        return PersonalVocabularyStore.candidates(reading: reading, base: base).filter { $0.count == syllableCount }
    }

    /// 精確整詞不存在時，才補足未標聲調；不更改音節、明確聲調或單字查詢。
    func compositionMatches(readings: [String], combinedReading: String? = nil,
                            allowToneCompletion: Bool = true) -> [CompositionMatch] {
        let reading = combinedReading ?? readings.joined()
        let exact = compositionCandidates(reading: reading, syllableCount: readings.count)
        if !exact.isEmpty {
            return exact.map { CompositionMatch(surface: $0, reading: reading, inferredToneCount: 0) }
        }
        guard allowToneCompletion, (2...8).contains(readings.count),
              readings.contains(where: { !containsToneMark($0) }),
              readings.allSatisfy({ !$0.isEmpty && $0.unicodeScalars.allSatisfy {
                  (0x3105...0x3129).contains($0.value) || Self.isToneMark($0)
              } }) else { return [] }
        let bases = readings.map(normalizeReading)
        var matches: [CompositionMatch] = []
        for variant in toneVariants(for: bases.joined()) {
            let syllables = SessionCtl.splitReadingIntoSyllables(variant)
            guard syllables.count == readings.count else { continue }
            var distance = 0
            var compatible = true
            for index in readings.indices {
                guard normalizeReading(syllables[index]) == bases[index],
                      !containsToneMark(readings[index]) || readings[index] == syllables[index] else {
                    compatible = false
                    break
                }
                if readings[index] != syllables[index] { distance += 1 }
            }
            guard compatible, distance > 0 else { continue }
            for surface in compositionCandidates(reading: variant, syllableCount: readings.count) {
                matches.append(CompositionMatch(surface: surface, reading: variant, inferredToneCount: distance))
            }
        }
        // 先以最少補調數選擇同詞異讀；最終仍由共用詞頻及上下文評分決定。
        matches.sort {
            if $0.inferredToneCount != $1.inferredToneCount { return $0.inferredToneCount < $1.inferredToneCount }
            if $0.reading != $1.reading { return $0.reading < $1.reading }
            return $0.surface < $1.surface
        }
        var seen = Set<String>()
        return matches.filter { seen.insert($0.surface).inserted }
    }

    /// 去調後相同的多音節讀音。
    func toneVariants(for base: String) -> [String] {
        Self.source.toneVariants(for: base) + (additionalToneVariants[base] ?? [])
    }

    func normalizeReading(_ reading: String) -> String { Self.baseReading(reading) }

    static func baseReading(_ reading: String) -> String {
        var scalars = String.UnicodeScalarView()
        for scalar in reading.unicodeScalars where !Self.isToneMark(scalar) {
            scalars.append(scalar)
        }
        return String(scalars)
    }

    func containsToneMark(_ reading: String) -> Bool {
        reading.unicodeScalars.contains(where: Self.isToneMark)
    }

    func canExtendToLongerPhrase(_ reading: String) -> Bool {
        additionalReadingPrefixes.contains(reading) || Self.sourceReadingPrefixes.contains(reading)
    }

    static func isDisplayableCandidate(_ candidate: String) -> Bool {
        guard !candidate.isEmpty else { return false }
        for scalar in candidate.unicodeScalars {
            if HanCharacter.contains(scalar) { continue }
            if allowedCandidatePunctuation.contains(scalar) { continue }
            return false
        }
        return true
    }

    /// 覆寫只能調整合法讀音的來源順位，不得建立去調或錯配別名。
    /// 新短語可依每個字的正式讀音組成；整詞讀音優先保留詞庫中的異讀與變調。
    static func validatedOverrides(_ overrides: [String: [String]]) -> [String: [String]] {
        validatedOverrides(overrides, common: sourceCommonCharacterMap, phrases: sourcePhraseCandidateMap)
    }

    private static func validatedOverrides(_ overrides: [String: [String]],
        common: CandidateMap, phrases: CandidateMap) -> [String: [String]] {
        guard !overrides.isEmpty else { return [:] }
        let characterReadings = sourceCharacterReadings
        return overrides.reduce(into: [:]) { result, entry in
            let (reading, values) = entry
            let valid = values.filter { value in
                if common[reading]?.contains(value) == true || phrases[reading]?.contains(value) == true { return true }
                guard !value.isEmpty, value.count <= 8 else { return false }
                var suffixes: Set<String> = [reading]
                for character in value {
                    var next: Set<String> = []
                    for suffix in suffixes {
                        for syllable in characterReadings[character] ?? [] where suffix.hasPrefix(syllable) {
                            next.insert(String(suffix.dropFirst(syllable.count)))
                        }
                    }
                    suffixes = next
                    if suffixes.isEmpty { return false }
                }
                return suffixes.contains("")
            }
            if !valid.isEmpty { result[reading] = valid }
        }
    }

    static func isInCommonMap(reading: String, surface: String) -> Bool {
        sourceCommonCharacterMap[reading]?.contains(surface) == true
    }

    static func loadPhraseContextStats() -> PhraseContextStats {
        PhraseContextStats()
    }

    private static func loadReadingPrefixes() -> Set<String> {
        var prefixes = Set<String>()
        for id in source.readings.indices {
            insertProperPrefixes(of: source.key(at: id), into: &prefixes)
        }
        return prefixes
    }

    private static func insertProperPrefixes(of reading: String, into prefixes: inout Set<String>) {
        var prefix = reading.dropLast()
        // 較長前綴已存在時，它的所有較短前綴也都已登錄。
        while !prefix.isEmpty && prefixes.insert(String(prefix)).inserted {
            prefix = prefix.dropLast()
        }
    }

    private func appendCandidates(forReading reading: String, into merged: inout [String], seen: inout Set<String>) {
        if let values = overrideCharacterMap[reading] {
            for value in values where seen.insert(value).inserted { merged.append(value) }
        }
        // 同一次讀音查詢涵蓋兩份來源，直接走訪候選，不配置中間陣列。
        guard let id = Self.source.id(for: reading) else { return }
        let record = Self.source.readings[id]
        func append(_ start: Int32) {
            var index = start
            while index >= 0 {
                let entry = Self.source.entries[Int(index)]
                if seen.insert(entry.surface).inserted { merged.append(entry.surface) }
                index = entry.next
            }
        }
        if reading.count > 1 {
            append(record.phrase)
            append(record.common)
        } else {
            append(record.common)
            append(record.phrase)
        }
    }

    private func isSingleSyllableReading(_ reading: String) -> Bool {
        var count = 0
        for character in reading where !character.unicodeScalars.contains(where: Self.isToneMark) {
            count += 1
            if count > 4 { return false }
        }
        return count > 0
    }
}
