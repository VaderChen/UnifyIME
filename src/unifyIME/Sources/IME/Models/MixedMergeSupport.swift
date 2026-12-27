import Foundation

struct MixedMergeAnalysis {
    let merge: RawSpanMergeResult
    let detectedEnglishCandidates: [(rawStart: Int, rawEnd: Int, text: String)]
}

struct MixedCompositionResolution {
    let analysis: MixedMergeAnalysis
    let materializedState: UnifiedCompositionState?
}

/// Shared mixed-input resolution used by both the live IME and CLI replay.
/// Keeping span analysis and state materialization here prevents the two entry
/// points from silently developing different Chinese/English boundary rules.
enum MixedCompositionResolver {
    private static let bopomofoGarbageSet = CharacterSet(
        charactersIn: "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˇˋˊ˙"
    )
    private typealias EnglishMatch = (coverage: RawSpanCoverage, isExact: Bool, selectionScore: Double)
    private static let englishCoverageCandidateCache = BoundedLRUCache<String, [EnglishMatch]>(capacity: 256)
    private static let incrementalTailReanalysisLength = 12
    private static let incrementalMergeCache = BoundedLRUCache<String, MixedMergeAnalysis>(capacity: 256)

    static func resolve(
        rawBuffer: String,
        primaryTargetID: String,
        primaryLanguageID: String,
        primaryBehavior: CompositionLanguageBehavior,
        primaryState: UnifiedCompositionState,
        primarySegments: [ComposedSegment]
    ) -> MixedCompositionResolution {
        if rawBuffer.count > maxMixedRawBufferLength {
            return resolveLongComposition(rawBuffer: rawBuffer, primaryTargetID: primaryTargetID,
                primaryLanguageID: primaryLanguageID, primaryBehavior: primaryBehavior,
                primaryState: primaryState)
        }
        let window = sourceWindow(state: primaryState, rawBuffer: rawBuffer, behavior: primaryBehavior)
        let resolution = resolveLanguages(rawBuffer: rawBuffer, primaryTargetID: primaryTargetID,
            primaryLanguageID: primaryLanguageID, primaryBehavior: primaryBehavior, primaryState: primaryState,
            primarySegments: primarySegments, window: window)
        return resolveSyllables(resolution, rawBuffer: rawBuffer, primaryTargetID: primaryTargetID, window: window)
    }

    /// 語言範圍決定後，再檢查每段中文的音節切分。
    private static func resolveSyllables(_ resolution: MixedCompositionResolution, rawBuffer: String,
        primaryTargetID: String,
        window: (state: UnifiedCompositionState, range: Range<Int>, rawStart: Int)?) -> MixedCompositionResolution {
        guard let window, !window.state.explicitLockedKeys.contains(where: {
            $0.start < window.range.upperBound && window.range.lowerBound < $0.start + $0.length
        }) else { return resolution }
        var state = resolution.materializedState ?? window.state
        let start = window.range.lowerBound
        let end = resolution.materializedState == nil ? window.range.upperBound : state.currentCompositionCursorIndex()
        let readings = state.allReadings
        let inputs = state.sourceInputs
        guard end <= inputs.count else { return resolution }
        /// 英文詞、語言間的空格，以及注音順序更正過的音節維持原狀。
        func isChinese(_ index: Int) -> Bool {
            !state.protectedKeys.contains(CompositionSegmentKey(start: index, length: 1, reading: readings[index]))
                && SessionCtl.mapKeySequence(inputs[index].trimmingCharacters(in: .whitespaces)) == readings[index]
        }
        var changes: [(range: Range<Int>, inputs: [String])] = []
        var first = start
        for index in start...end where index == end || !isChinese(index) {
            if first < index, let split = MixedSegmentation.syllables(in: Array(inputs[first..<index]),
                                                                    preceding: state.precedingEnglish) {
                changes.append((first..<index, split))
            }
            first = index + 1
        }
        guard !changes.isEmpty else { return resolution }
        state.readings = readings
        state.trailingReadings = []
        var cursor = end
        // 由後往前更換，前面的位置不受影響。
        for change in changes.reversed() {
            let updated = change.inputs.map { SessionCtl.mapKeySequence($0.trimmingCharacters(in: .whitespaces)) ?? "" }
            state.rebaseOverrides(replacing: change.range, insertedCount: updated.count, insertedRawInputs: change.inputs)
            state.readings.replaceSubrange(change.range, with: updated)
            cursor += updated.count - change.range.count
        }
        state.compositionCursorIndex = cursor
        state.rawReadingSymbols = SessionCtl.readingSymbols(state.readings)
        guard resolution.materializedState == nil else {
            return MixedCompositionResolution(analysis: resolution.analysis, materializedState: state)
        }
        let merge = RawSpanMergeResult(coverages: [RawSpanCoverage(targetID: primaryTargetID, start: 0,
            end: rawBuffer.count, text: rawBuffer, score: 100_000)], mergedText: rawBuffer,
            coveredRawLength: rawBuffer.count, fullCoverage: true)
        return MixedCompositionResolution(analysis: MixedMergeAnalysis(merge: merge,
            detectedEnglishCandidates: resolution.analysis.detectedEnglishCandidates), materializedState: state)
    }

    /// 同一串按鍵分數接近的其他切法，供本機模型依整句內容挑選。score 是與目前切法的分數差。
    /// 標點和人工確認過的範圍維持原狀，兩側分開比較。
    static func alternatives(to state: UnifiedCompositionState) -> [(state: UnifiedCompositionState, score: Double)] {
        let readings = state.allReadings
        let inputs = state.sourceInputs
        guard state.currentReading.isEmpty, inputs.count == readings.count else { return [] }
        let confirmed = Set(state.explicitLockedKeys.flatMap { $0.start..<($0.start + $0.length) })
        /// nil 表示不能更動，空陣列是語言間的空格。
        func units(at index: Int) -> [MixedSegmentation.Unit]? {
            guard !confirmed.contains(index) else { return nil }
            if state.automaticLockedKeys.contains(CompositionSegmentKey(start: index, length: 1, reading: readings[index])) {
                return inputs[index].isEmpty ? [] : [MixedSegmentation.Unit(keys: inputs[index], isEnglish: true)]
            }
            guard SessionCtl.mapKeySequence(inputs[index].trimmingCharacters(in: .whitespaces)) == readings[index] else { return nil }
            return [MixedSegmentation.Unit(keys: inputs[index], isEnglish: false)]
        }
        typealias Change = (range: Range<Int>, units: [MixedSegmentation.Unit])
        var choices: [(changes: [Change], score: Double)] = [([], 0)]
        var index = 0
        while index < readings.count {
            var end = index
            var current: [MixedSegmentation.Unit] = []
            while end < readings.count, let unit = units(at: end) { current += unit; end += 1 }
            let range = index..<end
            index = end + 1
            let options = MixedSegmentation.alternatives(to: current, preceding: state.precedingEnglish)
            guard let base = options.first(where: { $0.units == current })?.score else { continue }
            let changes = options.filter { $0.units != current }
            choices = Array((choices + choices.flatMap { choice in
                changes.map { (choice.changes + [(range, $0.units)], choice.score + $0.score - base) }
            }).sorted { $0.score > $1.score }.prefix(2 * MixedSegmentation.alternativeLimit))
        }
        return choices.filter { !$0.changes.isEmpty }.prefix(MixedSegmentation.alternativeLimit - 1).map { choice in
            var result = state
            result.readings = readings
            result.trailingReadings = []
            for change in choice.changes.reversed() { replace(change.range, with: change.units, in: &result) }
            // 游標後方不變。
            result.compositionCursorIndex = max(0, result.readings.count - readings.count + state.currentCompositionCursorIndex())
            result.rawReadingSymbols = SessionCtl.readingSymbols(result.readings)
            return (result, choice.score)
        }
    }

    private static func replace(_ range: Range<Int>, with units: [MixedSegmentation.Unit], in state: inout UnifiedCompositionState) {
        var readings: [String] = []
        var inputs: [String] = []
        var english: [CompositionSegmentKey: String] = [:]
        func append(_ text: String, _ input: String) {
            english[CompositionSegmentKey(start: range.lowerBound + readings.count, length: 1, reading: text)] = text
            readings.append(text)
            inputs.append(input)
        }
        for (index, unit) in units.enumerated() {
            if index > 0, unit.isEnglish || units[index - 1].isEnglish { append(" ", "") }
            if unit.isEnglish {
                let surface = EnglishIMEEngine.mixedEnglishEvidence(for: unit.keys)?.surface ?? unit.keys
                append(EnglishIMEEngine.hasSameLetters(unit.keys, surface) ? surface : unit.keys, unit.keys)
            } else {
                readings.append(SessionCtl.mapKeySequence(unit.keys.trimmingCharacters(in: .whitespaces)) ?? "")
                inputs.append(unit.keys)
            }
        }
        state.rebaseOverrides(replacing: range, insertedCount: readings.count, insertedRawInputs: inputs)
        state.readings.replaceSubrange(range, with: readings)
        for (key, text) in english {
            state.segmentOverrides[key] = text
            state.automaticLockedKeys.insert(key)
        }
    }

    private static func resolveLanguages(
        rawBuffer: String,
        primaryTargetID: String,
        primaryLanguageID: String,
        primaryBehavior: CompositionLanguageBehavior,
        primaryState: UnifiedCompositionState,
        primarySegments: [ComposedSegment],
        window: (state: UnifiedCompositionState, range: Range<Int>, rawStart: Int)?
    ) -> MixedCompositionResolution {
        // 獨立查詢沿用英文正式名稱。跨語言片段則使用實際輸入的拼字。
        let exactFullEnglishCandidate = EnglishIMEEngine.exactSurfaceCandidates(for: rawBuffer).first
            ?? (rawBuffer.count >= 4 ? EnglishIMEEngine.mixedEnglishEvidence(for: rawBuffer)?.surface : nil)
        let hasExactFullEnglishMatch = exactFullEnglishCandidate != nil
        let hasStableEnglishPrefix = !hasExactFullEnglishMatch && isStableWholeEnglishPrefix(rawBuffer)
        // 短英文也可能是完整注音鍵序；詞庫已有中文依據時保留中文路徑。
        let pendingReading = primaryState.currentReading
        let lexicon = SessionCtl.traditionalChineseProvider.lexicon
        let hasExactPendingChinese = !(lexicon.commonCharacterMap[pendingReading] ?? []).isEmpty
        let ambiguousShortEnglish = rawBuffer.count <= 3 && (hasExactPendingChinese ||
            primarySegments.contains { LexiconStore.isDisplayableCandidate($0.value) })
        // 純字母也是連續第一聲的有效鍵序。整段可精確組成有詞頻的中文詞時，
        // 仍可從候選窗選英文，預設組字保留完整中文。
        let hasFullChineseWord = window.map { source -> Bool in
            guard (2...8).contains(source.range.count) else { return false }
            let syllables = Array(source.state.allReadings[source.range])
            let weights = LexiconStore.loadPhraseContextStats().readingSurfaceWeights
            if weights[syllables.joined()]?.contains(where: {
                $0.value > 0 && $0.key.count == syllables.count && LexiconStore.isDisplayableCandidate($0.key)
            }) == true { return true }
            guard syllables.contains(where: { !lexicon.containsToneMark($0) }) else { return false }
            return lexicon.compositionMatches(readings: syllables).contains {
                (weights[$0.reading]?[$0.surface] ?? 0) > 0
            }
        } ?? false
        let prefersWholeEnglishSpan = !hasFullChineseWord
            && ((hasExactFullEnglishMatch && !ambiguousShortEnglish) || hasStableEnglishPrefix)
        let previousIncrementalAnalysis = cachedIncrementalAnalysis(
            for: String(rawBuffer.dropLast())
        )
        var fixedPrimaryCoverages = prefersWholeEnglishSpan
            ? []
            : buildFixedPrimaryCoverages(
                from: primarySegments,
                rawBufferLength: rawBuffer.count,
                activeRawStart: window?.rawStart,
                state: primaryState,
                primaryTargetID: primaryTargetID,
                primaryLanguageID: primaryLanguageID
            )
        if ambiguousShortEnglish, fixedPrimaryCoverages.isEmpty, hasExactPendingChinese,
           let value = lexicon.commonCharacterMap[pendingReading]?.first {
            fixedPrimaryCoverages = [RawSpanCoverage(targetID: primaryTargetID, start: 0,
                end: rawBuffer.count, text: value, score: 100_000)]
        }
        var protectedPhoneticCoverages: [RawSpanCoverage] = []
        if !prefersWholeEnglishSpan && !hasFullChineseWord {
            let strongEnglishCoverages = strongestExactEnglishCoverages(in: rawBuffer)
            if !strongEnglishCoverages.isEmpty {
                protectedPhoneticCoverages = attestedPhoneticCoverages(in: rawBuffer,
                    crossing: strongEnglishCoverages, primaryTargetID: primaryTargetID, behavior: primaryBehavior)
                let remainingEnglish = strongEnglishCoverages.filter { english in
                    !protectedPhoneticCoverages.contains { chinese in
                        chinese.start < english.end && english.start < chinese.end
                    }
                }
                fixedPrimaryCoverages.removeAll { existing in
                    protectedPhoneticCoverages.contains { chinese in
                        chinese.start < existing.end && existing.start < chinese.end
                    }
                }
                // Keep only the stable Chinese prefix before the first exact
                // English span. Recompute gaps between/after English spans
                // locally: those are the regions where a whole-buffer phonetic
                // preview can be polluted (for example 一啟 vs 一起). This also
                // avoids replaying the unchanged sentence prefix on every key.
                let firstEnglishStart = remainingEnglish.map(\.start).min() ?? rawBuffer.count
                let stablePrimaryPrefix = fixedPrimaryCoverages.filter {
                    $0.end <= firstEnglishStart
                }
                // 不跨會話沿用僅依字串快取的決策；已確認內容由來源範圍保護。
                fixedPrimaryCoverages = nonOverlappingCoverages(stablePrimaryPrefix
                    + protectedPhoneticCoverages + remainingEnglish)
            }
        }
        var analysis: MixedMergeAnalysis
        if prefersWholeEnglishSpan,
           let englishTargetID = CompositionLanguageRegistry.targets.first(where: { $0.id == "english-ime" })?.id {
            let englishText = exactFullEnglishCandidate ?? rawBuffer
            let exactCoverage = RawSpanCoverage(
                targetID: englishTargetID,
                start: 0,
                end: rawBuffer.count,
                text: englishText,
                score: (hasExactFullEnglishMatch ? 1_000_000 : 900_000) + Double(rawBuffer.count * 100)
            )
            // 已確定整段英文時，保留英文候選，直接使用整段覆蓋。
            var detected = detectedEnglishCandidates(in: rawBuffer)
            if !detected.contains(where: {
                $0.rawStart == 0 && $0.rawEnd == rawBuffer.count && $0.text == englishText
            }) {
                detected.append((rawStart: 0, rawEnd: rawBuffer.count, text: englishText))
            }
            analysis = MixedMergeAnalysis(
                merge: RawSpanMergeResult(
                    coverages: [exactCoverage],
                    mergedText: englishText,
                    coveredRawLength: rawBuffer.count,
                    fullCoverage: true
                ),
                detectedEnglishCandidates: detected
            )
        } else {
            analysis = MixedMergeSupport.analyze(rawBuffer: rawBuffer, primaryTargetID: primaryTargetID,
                fixedPrimaryCoverages: fixedPrimaryCoverages,
                preferIncrementalTailOptimization: previousIncrementalAnalysis != nil)
            if hasFullChineseWord {
                return MixedCompositionResolution(analysis: analysis, materializedState: nil)
            }
            // 暫留的拉丁原鍵串可能正好是已知的多音節中文詞。
            // 只有英文詞庫和可延伸前綴皆無依據時，才用精確注音詞覆蓋該區段。
            let englishCoverages = analysis.merge.coverages.filter { $0.targetID == "english-ime" }
            let provisionalEnglish = englishCoverages.filter { coverage in
                coverage.text.utf8.allSatisfy { (65...90).contains($0) || (97...122).contains($0) } &&
                    EnglishIMEEngine.mixedEnglishEvidence(for: coverage.text) == nil &&
                    !EnglishIMEEngine.canExtendMixedEnglishToken(coverage.text)
            }
            let recovered = attestedPhoneticCoverages(in: rawBuffer, crossing: provisionalEnglish,
                primaryTargetID: primaryTargetID, behavior: primaryBehavior, includeAlignedSpans: true).filter { chinese in
                    !englishCoverages.contains { english in
                        chinese.start < english.end && english.start < chinese.end && !provisionalEnglish.contains(english)
                    }
                }
            if !recovered.isEmpty {
                fixedPrimaryCoverages.removeAll { existing in
                    recovered.contains { $0.start < existing.end && existing.start < $0.end }
                }
                fixedPrimaryCoverages = nonOverlappingCoverages(fixedPrimaryCoverages + recovered)
                protectedPhoneticCoverages += recovered
                analysis = MixedMergeSupport.analyze(rawBuffer: rawBuffer, primaryTargetID: primaryTargetID,
                    fixedPrimaryCoverages: fixedPrimaryCoverages,
                    preferIncrementalTailOptimization: previousIncrementalAnalysis != nil)
            }
        }
        if let englishText = exactFullEnglishCandidate,
           !analysis.detectedEnglishCandidates.contains(where: {
               $0.rawStart == 0 && $0.rawEnd == rawBuffer.count && $0.text == englishText
           }) {
            analysis = MixedMergeAnalysis(merge: analysis.merge,
                detectedEnglishCandidates: analysis.detectedEnglishCandidates + [(0, rawBuffer.count, englishText)])
        }
        let resegmented = !prefersWholeEnglishSpan
            && resegment(&analysis, rawBuffer: rawBuffer, primaryTargetID: primaryTargetID, window: window)
        storeIncrementalAnalysis(analysis, for: rawBuffer)

        // 尚待聲調的合法音節不能因第一聲沒有字，就被當作英文原鍵串送入正文。
        // 僅保護沒有英文詞依據的待完成尾端；完整英文與既有英文前綴照常辨識。
        // 尾端已判為中文時不受影響，前面的英文仍要套用。
        let pendingRaw = primaryState.pendingRawInput
        if !pendingReading.isEmpty, !hasExactPendingChinese,
           analysis.merge.coverages.last?.targetID != primaryTargetID,
           BopomofoOrderCorrection.normalize(pendingReading) != nil,
           !pendingRaw.isEmpty, rawBuffer.hasSuffix(pendingRaw),
           EnglishIMEEngine.mixedEnglishEvidence(for: pendingRaw) == nil,
           !prefersWholeEnglishSpan {
            return MixedCompositionResolution(analysis: analysis, materializedState: nil)
        }

        let merge = analysis.merge
        let usesSecondaryTarget = merge.coverages.contains { $0.targetID != primaryTargetID }
        let recoveredChinese = (resegmented || !protectedPhoneticCoverages.isEmpty) && primaryState.automaticLockedKeys.contains {
            primaryState.segmentOverrides[$0]?.unicodeScalars.contains(where: {
                $0.isASCII && CharacterSet.letters.contains($0)
            }) == true
        }
        guard merge.fullCoverage, usesSecondaryTarget || recoveredChinese else {
            return MixedCompositionResolution(analysis: analysis, materializedState: nil)
        }

        guard let window else {
            return MixedCompositionResolution(analysis: analysis, materializedState: nil)
        }
        // 自動辨識不能跨越人工確認；使用者仍可用局部候選明確更正。
        guard !window.state.explicitLockedKeys.contains(where: {
            $0.start < window.range.upperBound && window.range.lowerBound < $0.start + $0.length
        }) else { return MixedCompositionResolution(analysis: analysis, materializedState: nil) }
        let replacement = materialize(
            merge: merge,
            rawBuffer: rawBuffer,
            primaryTargetID: primaryTargetID,
            primaryBehavior: primaryBehavior
        )
        guard replacement.sourceInputs.joined() == rawBuffer else {
            return MixedCompositionResolution(analysis: analysis, materializedState: nil)
        }
        var state = window.state
        // rebaseOverrides 只失效交錯範圍；視窗外已解析的英文必須保留。
        state.readings = state.allReadings
        state.trailingReadings = []
        state.rebaseOverrides(replacing: window.range, insertedCount: replacement.readings.count,
            insertedRawInputs: replacement.sourceInputs)
        state.readings.replaceSubrange(window.range, with: replacement.readings)
        for (key, value) in replacement.segmentOverrides {
            let shifted = CompositionSegmentKey(start: window.range.lowerBound + key.start,
                length: key.length, reading: key.reading)
            state.segmentOverrides[shifted] = value
            state.automaticLockedKeys.insert(shifted)
        }
        state.compositionCursorIndex = window.range.lowerBound + replacement.readings.count
        state.rawReadingSymbols = state.readings.joined().map(String.init)
        return MixedCompositionResolution(analysis: analysis, materializedState: state)
    }

    /// 逐段判斷只看英文詞附近。再以整串按鍵的中英詞頻檢查一次，明顯較合理時才更換英文範圍。
    private static func resegment(_ analysis: inout MixedMergeAnalysis, rawBuffer: String, primaryTargetID: String,
        window: (state: UnifiedCompositionState, range: Range<Int>, rawStart: Int)?) -> Bool {
        guard let window, let englishTargetID = CompositionLanguageRegistry.targets.first(where: { $0.id == "english-ime" })?.id
        else { return false }
        // 注音順序更正過的音節無法直接對照按鍵，只有更換前後都是英文時才不受影響。
        var reordered: [Range<Int>] = []
        var offset = 0
        for (raw, reading) in zip(window.state.sourceInputs[window.range], window.state.allReadings[window.range]) {
            if SessionCtl.mapKeySequence(raw.trimmingCharacters(in: .whitespaces)) != reading {
                reordered.append(offset..<(offset + raw.count))
            }
            offset += raw.count
        }
        func coversReordered(_ english: [Range<Int>]) -> Bool {
            reordered.allSatisfy { $0.allSatisfy { key in english.contains { $0.contains(key) } } }
        }
        // 有一段中文無法組成時，逐段判斷的結果不會採用，實際上等於整串當成中文。
        let current = analysis.merge.fullCoverage
            ? analysis.merge.coverages.filter { $0.targetID == englishTargetID }.map { $0.start..<$0.end } : []
        guard coversReordered(current),
              let ranges = MixedSegmentation.englishRanges(in: rawBuffer, replacing: current,
                                                           preceding: window.state.precedingEnglish),
              coversReordered(ranges) else { return false }
        let characters = Array(rawBuffer)
        var coverages: [RawSpanCoverage] = []
        var cursor = 0
        func append(_ range: Range<Int>, _ targetID: String, _ text: String) {
            guard !range.isEmpty else { return }
            coverages.append(RawSpanCoverage(targetID: targetID, start: range.lowerBound, end: range.upperBound,
                text: text, score: 100_000 + Double(range.count * 100)))
        }
        for range in ranges {
            append(cursor..<range.lowerBound, primaryTargetID, String(characters[cursor..<range.lowerBound]))
            let token = String(characters[range])
            append(range, englishTargetID, EnglishIMEEngine.mixedEnglishEvidence(for: token)?.surface ?? token)
            cursor = range.upperBound
        }
        append(cursor..<characters.count, primaryTargetID, String(characters[cursor...]))
        analysis = MixedMergeAnalysis(merge: RawSpanMergeResult(coverages: coverages,
            mergedText: coverages.map(\.text).joined(), coveredRawLength: characters.count, fullCoverage: true),
            detectedEnglishCandidates: analysis.detectedEnglishCandidates)
        return true
    }

    /// 長組字仍逐段使用相同解析器。每段最多 120 鍵，優先在音節結束處
    /// 分段，不因整句長度停用英文；最後一段保留尚未完成的音節。
    private static func resolveLongComposition(rawBuffer: String, primaryTargetID: String,
        primaryLanguageID: String, primaryBehavior: CompositionLanguageBehavior,
        primaryState: UnifiedCompositionState) -> MixedCompositionResolution {
        let empty = MixedMergeAnalysis(merge: RawSpanMergeResult(coverages: [], mergedText: "",
            coveredRawLength: 0, fullCoverage: false), detectedEnglishCandidates: [])
        guard let window = sourceWindow(state: primaryState, rawBuffer: rawBuffer, behavior: primaryBehavior),
              !window.state.explicitLockedKeys.contains(where: {
                  $0.start < window.range.upperBound && window.range.lowerBound < $0.start + $0.length
              }) else { return MixedCompositionResolution(analysis: empty, materializedState: nil) }
        let characters = Array(rawBuffer)
        var offset = 0
        var replacement = UnifiedCompositionState()
        var coverages: [RawSpanCoverage] = []
        var detected: [(rawStart: Int, rawEnd: Int, text: String)] = []
        var applied = false
        var previousTargetID: String?
        // 使用實際來源音節邊界，避免切斷多鍵注音；分隔鍵可避免切開英文詞。
        var sourceBoundaries = Set<Int>()
        var sourceOffset = 0
        for source in window.state.sourceInputs[window.range] {
            sourceOffset += source.count
            sourceBoundaries.insert(sourceOffset)
        }
        while offset < characters.count {
            let limit = min(offset + maxMixedRawBufferLength, characters.count)
            var end = limit
            if limit < characters.count {
                let boundaries = sourceBoundaries.filter { $0 > offset && $0 <= limit }
                let separated = boundaries.filter {
                    $0 >= offset + maxMixedRawBufferLength / 2 && !characters[$0 - 1].isLetter
                }
                // 沒有聲調／分隔鍵的長英文串，改在已完整辨識的詞尾分段。
                // 保留視窗末端作下一段，避免把可延伸的英文前綴當成完整詞尾。
                let prefix = String(characters[offset..<limit])
                let englishEnd = separated.isEmpty ? strongestExactEnglishCoverages(in: prefix).filter {
                    $0.end >= maxMixedRawBufferLength / 2 && $0.end < prefix.count
                        && EnglishIMEEngine.mixedEnglishEvidence(
                            for: String(characters[(offset + $0.start)..<(offset + $0.end)])) != nil
                }.map { offset + $0.end }.max() : nil
                end = separated.max() ?? englishEnd ?? boundaries.max() ?? limit
            }
            let chunk = String(characters[offset..<end])
            var local = UnifiedCompositionState()
            local.precedingEnglish = primaryState.precedingEnglish
            primaryBehavior.feed(token: chunk, state: &local)
            let result = resolve(rawBuffer: chunk, primaryTargetID: primaryTargetID,
                primaryLanguageID: primaryLanguageID, primaryBehavior: primaryBehavior,
                primaryState: local,
                primarySegments: UnifiedCompositionEngine.predict(local).presentation.displayedSegments)
            if let resolved = result.materializedState {
                local = resolved
                applied = true
            }
            if end < characters.count, !local.currentReading.isEmpty {
                primaryBehavior.feed(token: "<space>", state: &local)
            }
            let firstTarget = result.materializedState == nil ? primaryTargetID
                : (result.analysis.merge.coverages.first?.targetID ?? primaryTargetID)
            if let previousTargetID, previousTargetID != primaryTargetID || firstTarget != primaryTargetID {
                let key = CompositionSegmentKey(start: replacement.readings.count, length: 1, reading: " ")
                replacement.readings.append(" ")
                replacement.readingRawInputs.append("")
                replacement.segmentOverrides[key] = " "
                replacement.automaticLockedKeys.insert(key)
            }
            previousTargetID = result.materializedState == nil ? primaryTargetID
                : (result.analysis.merge.coverages.last?.targetID ?? primaryTargetID)
            let start = replacement.readings.count
            replacement.readingRawInputs += local.sourceInputs
            replacement.readings += local.allReadings
            replacement.currentReading = local.currentReading
            replacement.pendingRawInput = local.pendingRawInput
            for (key, value) in local.segmentOverrides {
                let shifted = CompositionSegmentKey(start: start + key.start, length: key.length, reading: key.reading)
                replacement.segmentOverrides[shifted] = value
                if local.automaticLockedKeys.contains(key) { replacement.automaticLockedKeys.insert(shifted) }
            }
            coverages += result.analysis.merge.coverages.map {
                RawSpanCoverage(targetID: $0.targetID, start: offset + $0.start, end: offset + $0.end,
                    text: $0.text, score: $0.score)
            }
            detected += result.analysis.detectedEnglishCandidates.map { (offset + $0.rawStart, offset + $0.rawEnd, $0.text) }
            offset = end
        }
        let analysis = MixedMergeAnalysis(merge: RawSpanMergeResult(coverages: coverages,
            mergedText: coverages.map(\.text).joined(), coveredRawLength: coverages.reduce(0) { $0 + $1.end - $1.start },
            fullCoverage: coverages.reduce(0) { $0 + $1.end - $1.start } == rawBuffer.count),
            detectedEnglishCandidates: detected)
        guard applied, replacement.sourceInputs.joined() + replacement.pendingRawInput == rawBuffer else {
            return MixedCompositionResolution(analysis: analysis, materializedState: nil)
        }
        var state = window.state
        state.readings = state.allReadings
        state.trailingReadings = []
        state.rebaseOverrides(replacing: window.range, insertedCount: replacement.readings.count,
            insertedRawInputs: replacement.sourceInputs)
        state.readings.replaceSubrange(window.range, with: replacement.readings)
        for (key, value) in replacement.segmentOverrides {
            let shifted = CompositionSegmentKey(start: window.range.lowerBound + key.start, length: key.length, reading: key.reading)
            state.segmentOverrides[shifted] = value
            if replacement.automaticLockedKeys.contains(key) { state.automaticLockedKeys.insert(shifted) }
        }
        let cursor = window.range.lowerBound + replacement.readings.count
        state.compositionCursorIndex = cursor
        state.currentReading = replacement.currentReading
        state.pendingRawInput = replacement.pendingRawInput
        if !state.currentReading.isEmpty {
            state.trailingReadings = Array(state.readings.dropFirst(cursor))
            state.readings = Array(state.readings.prefix(cursor))
        }
        state.rawReadingSymbols = (state.allReadings.joined() + state.currentReading).map(String.init)
        return MixedCompositionResolution(analysis: analysis, materializedState: state)
    }

    /// 英文片段若截斷可精確組成常用詞的注音，保留整個詞的原始鍵序。
    private static func attestedPhoneticCoverages(in rawBuffer: String, crossing english: [RawSpanCoverage],
        primaryTargetID: String, behavior: CompositionLanguageBehavior,
        includeAlignedSpans: Bool = false) -> [RawSpanCoverage] {
        guard !english.isEmpty else { return [] }
        var state = UnifiedCompositionState()
        behavior.feed(token: rawBuffer, state: &state)
        if !state.currentReading.isEmpty { behavior.feed(token: "<space>", state: &state) }
        let readings = state.allReadings
        let rawUnits = state.sourceInputs
        guard readings.count >= 2, rawUnits.count == readings.count, rawUnits.joined() == rawBuffer else { return [] }

        var offsets = [0]
        for raw in rawUnits { offsets.append(offsets.last! + raw.count) }
        let boundaries = Set(offsets)
        let crossings = includeAlignedSpans ? english : english.filter {
            !boundaries.contains($0.start) || !boundaries.contains($0.end)
        }
        let weights = LexiconStore.loadPhraseContextStats().readingSurfaceWeights
        let alignedPhrases = includeAlignedSpans ? [] : alignedPhoneticPhraseRanges(rawBuffer: rawBuffer,
            offsets: offsets, rawUnits: rawUnits, readings: readings, english: english, weights: weights)
        guard !crossings.isEmpty || !alignedPhrases.isEmpty else { return [] }
        var supported: [RawSpanCoverage] = []
        for start in 0..<(readings.count - 1) {
            var reading = readings[start]
            for end in (start + 2)...min(readings.count, start + 8) {
                reading += readings[end - 1]
                let rawStart = offsets[start]
                let rawEnd = offsets[end]
                guard alignedPhrases.contains(rawStart..<rawEnd) ||
                        crossings.contains(where: { rawStart <= $0.start && $0.end <= rawEnd }),
                      let words = weights[reading],
                      let preferred = words.filter({ $0.value >= 20 && $0.key.count == end - start
                          && LexiconStore.isDisplayableCandidate($0.key) }).max(by: {
                              $0.value == $1.value ? $0.key > $1.key : $0.value < $1.value
                          }) else { continue }
                supported.append(RawSpanCoverage(targetID: primaryTargetID, start: rawStart,
                    end: rawEnd, text: preferred.key, score: 100_000 + preferred.value))
            }
        }
        return nonOverlappingCoverages(supported)
    }

    /// 短英文與數個完整注音重疊時，以緊接的聲調及現有詞庫確認組字範圍。
    private static func alignedPhoneticPhraseRanges(rawBuffer: String, offsets: [Int], rawUnits: [String],
        readings: [String], english: [RawSpanCoverage], weights: LexiconStore.ReadingTable) -> Set<Range<Int>> {
        let keys = Array(rawBuffer.utf8)
        // 非 ASCII 字元的陣列位置與原始按鍵範圍不同。
        guard keys.count == rawBuffer.count else { return [] }
        func rawKeyRange(_ range: Range<Int>) -> Range<Int> {
            offsets[range.lowerBound]..<offsets[range.upperBound]
        }
        func attested(_ range: Range<Int>) -> Bool {
            weights[readings[range].joined()]?.contains {
                $0.value >= 20 && $0.key.count == range.count && LexiconStore.isDisplayableCandidate($0.key)
            } == true
        }
        func clearOfOtherEnglish(_ range: Range<Int>, span: RawSpanCoverage) -> Bool {
            !english.contains {
                $0 != span && $0.start < range.upperBound && range.lowerBound < $0.end
            }
        }
        var result = Set<Range<Int>>()
        for span in english {
            guard (2...3).contains(span.end - span.start),
                  keys[span.start..<span.end].allSatisfy({ (97...122).contains($0) }),
                  let first = offsets.firstIndex(of: span.start),
                  let following = offsets.firstIndex(of: span.end), following - first >= 2,
                  following < rawUnits.count, let toneKey = rawUnits[following].last,
                  let tone = SessionCtl.bopomofoMap[String(toneKey)], SessionCtl.isToneMarkSymbol(tone) else { continue }
            let word = first..<(following + 1)
            let whole = rawKeyRange(word)
            if clearOfOtherEnglish(whole, span: span), attested(word) {
                result.insert(whole)
                continue
            }
            // 也容許兩個相鄰的精確中文詞共同跨過英文區段。
            for start in max(0, first - 1)...first {
                for boundary in (start + 2)...following where attested(start..<boundary) {
                    let minimumEnd = max(following + 1, boundary + 2)
                    let maximumEnd = min(readings.count, boundary + 4)
                    guard minimumEnd <= maximumEnd else { continue }
                    for end in minimumEnd...maximumEnd where attested(boundary..<end) {
                        guard clearOfOtherEnglish(rawKeyRange(start..<end), span: span) else { continue }
                        result.insert(rawKeyRange(start..<boundary))
                        result.insert(rawKeyRange(boundary..<end))
                    }
                }
            }
        }
        return result
    }

    private static func sourceWindow(state: UnifiedCompositionState, rawBuffer: String,
        behavior: CompositionLanguageBehavior) -> (state: UnifiedCompositionState, range: Range<Int>, rawStart: Int)? {
        guard !rawBuffer.isEmpty else { return nil }
        var completed = state
        if !completed.currentReading.isEmpty { behavior.feed(token: "<space>", state: &completed) }
        let units = completed.sourceInputs
        let end = completed.currentCompositionCursorIndex()
        guard end <= units.count else { return nil }
        let rawEnd = units.prefix(end).reduce(0) { $0 + $1.count }
        let rawStart = rawEnd - rawBuffer.count
        guard rawStart >= 0 else { return nil }
        var offset = 0
        for start in 0..<end {
            if offset == rawStart, units[start..<end].joined() == rawBuffer {
                return (completed, start..<end, rawStart)
            }
            offset += units[start].count
        }
        return nil
    }

    private static func cachedIncrementalAnalysis(for rawBuffer: String) -> MixedMergeAnalysis? {
        guard !rawBuffer.isEmpty else { return nil }
        return incrementalMergeCache.value(for: rawBuffer)
    }

    private static func storeIncrementalAnalysis(_ analysis: MixedMergeAnalysis, for rawBuffer: String) {
        incrementalMergeCache.store(analysis, for: rawBuffer)
    }

    private static func nonOverlappingCoverages(_ coverages: [RawSpanCoverage]) -> [RawSpanCoverage] {
        let sorted = coverages.sorted {
            if $0.start != $1.start { return $0.start < $1.start }
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.end > $1.end
        }
        var result: [RawSpanCoverage] = []
        var cursor = 0
        for coverage in sorted {
            guard coverage.end > coverage.start, coverage.start >= cursor else { continue }
            result.append(coverage)
            cursor = coverage.end
        }
        return result
    }

    private static func isLetterKey(_ byte: UInt8) -> Bool {
        (97...122).contains(byte) || (65...90).contains(byte)
    }

    /// Keeps an unfinished English word intact after the user has already
    /// typed a trustworthy English prefix. For example, `everyb` remains one
    /// provisional span because `every` is exact and the whole token can still
    /// extend to `everybody`, instead of becoming `every` + a Chinese `b` span.
    private static func isStableWholeEnglishPrefix(_ rawBuffer: String) -> Bool {
        let bytes = rawBuffer.utf8
        guard bytes.count >= 4, bytes.allSatisfy(isLetterKey) else { return false }

        // 完整英文詞之後的字母多半不是另一個詞的開頭。先查後段，再查前段是否為完整的詞。
        let extends = EnglishIMEEngine.canExtendToken(rawBuffer)
        for length in 1...(bytes.count - 3) {
            let end = bytes.index(bytes.endIndex, offsetBy: -length)
            if !extends {
                let suffix = String(rawBuffer[end...])
                guard EnglishIMEEngine.canExtendToken(suffix),
                      !EnglishIMEEngine.isExactWord(suffix),
                      EnglishIMEEngine.mixedEnglishEvidence(for: suffix) == nil else { continue }
            }
            if EnglishIMEEngine.isExactWord(String(rawBuffer[..<end])) { return true }
        }
        return false
    }

    /// Picks a non-overlapping set of exact English words from a longer mixed
    /// raw buffer. These spans replace overlapping fixed Chinese preview spans;
    /// otherwise a locally valid phonetic segment can permanently hide words
    /// such as `project`, `everybody`, or `input token` in a long sentence.
    private static func strongestExactEnglishCoverages(in rawBuffer: String) -> [RawSpanCoverage] {
        guard let englishTargetID = CompositionLanguageRegistry.targets.first(where: { $0.id == "english-ime" })?.id else {
            return []
        }
        let characters = Array(rawBuffer)
        guard characters.count >= 2 else { return [] }

        let coverageCandidates = cachedEnglishCoverageCandidates(
            in: rawBuffer,
            englishTargetID: englishTargetID
        )
        var candidatesByStart: [Int: [EnglishMatch]] = [:]
        // 英文詞長不能以破壞相鄰中文音節為代價。只檢查已有明確聲調
        // 結束的下一音節；未完成尾端與後續英文仍維持原有候選資格。
        var boundaryValidity: [Int: Bool] = [:]
        func hasValidFollowingBoundary(_ end: Int) -> Bool {
            if let cached = boundaryValidity[end] { return cached }
            var rawSyllables = ""
            var valid = true
            for index in end..<min(end + 4, characters.count) {
                guard let symbol = SessionCtl.mapKeySequence(String(characters[index])) else { break }
                rawSyllables.append(characters[index])
                if symbol.contains(where: { "ˊˇˋ˙".contains($0) }) {
                    var state = UnifiedCompositionState()
                    CompositionLanguageRegistry.primary.feed(token: rawSyllables, state: &state)
                    let readings = state.allReadings + (state.currentReading.isEmpty ? [] : [state.currentReading])
                    let lexicon = SessionCtl.traditionalChineseProvider.lexicon
                    valid = !readings.isEmpty && readings.allSatisfy { reading in
                        let candidates = (lexicon.commonCharacterMap[reading] ?? [])
                            + (lexicon.overrideCharacterMap[reading] ?? [])
                        return candidates.contains(where: LexiconStore.isDisplayableCandidate)
                    }
                    break
                }
            }
            boundaryValidity[end] = valid
            return valid
        }
        // 短英文只有在可信邊界上才參與混打。完整中文音節保留給注音，
        // 除非短詞緊接另一個完整英文詞，形成連續的英文片段。
        let wordEnds = Set(coverageCandidates.lazy.filter {
            $0.isExact && $0.coverage.end - $0.coverage.start >= 4
        }.map { $0.coverage.end })
        let lexicon = SessionCtl.traditionalChineseProvider.lexicon
        func acceptsShortWord(_ coverage: RawSpanCoverage) -> Bool {
            let start = coverage.start
            let end = coverage.end
            let followsEnglish = wordEnds.contains(start)
            guard followsEnglish || start == 0 || "3467 ".contains(characters[start - 1]) else { return false }
            if start == 0 && end == characters.count { return false }
            // 後方的注音韻母與聲調能補成同一個音節時，不切走音節開頭。
            // 例如任何聲母／介音都可能碰巧符合兩個英文字母的縮寫。
            func isChineseSyllable(_ range: Range<Int>) -> Bool {
                guard let reading = SessionCtl.mapKeySequence(String(characters[range])) else { return false }
                return lexicon.commonCharacterMap[reading]?.contains(where: { $0.count == 1 }) == true
            }
            func startsSyllable(_ key: Character) -> Bool {
                SessionCtl.bopomofoMap[String(key)].map { ("ㄅ"..."ㄙ").contains($0) } ?? false
            }
            // 也檢查「第一聲完整音節＋下一音節開頭」碰巧拼成英文的情形。
            for onset in start..<end where onset == start || isChineseSyllable(start..<onset) {
                let limit = min(onset + 4, characters.count)
                guard end < limit else { continue }
                for stop in end..<limit {
                    guard let symbol = SessionCtl.bopomofoMap[String(characters[stop])] else { break }
                    if SessionCtl.isToneMarkSymbol(symbol) {
                        if isChineseSyllable(onset..<(stop + 1)) { return false }
                        break
                    }
                    // 第一聲沒有聲調鍵。下一鍵是聲母時，這個音節已經打完。
                    if stop + 1 < characters.count, startsSyllable(characters[stop + 1]),
                       isChineseSyllable(onset..<(stop + 1)) { return false }
                }
            }
            if followsEnglish { return true }
            if let reading = SessionCtl.mapKeySequence(String(characters[start..<end])),
               let entries = lexicon.commonCharacterMap[reading],
               entries.contains(where: { $0.count == 1 }) { return false }
            return true
        }
        // 單字延伸若會拆散緊鄰的精確中文詞，保留原本已成立的完整英文詞。
        let completeSpans = Set(coverageCandidates.lazy.filter(\.isExact).map {
            $0.coverage.start..<$0.coverage.end
        })
        let weights = LexiconStore.loadPhraseContextStats().readingSurfaceWeights
        var nextWordSupport: [Int: Bool] = [:]
        func followedByAttestedWord(at start: Int) -> Bool {
            if let cached = nextWordSupport[start] { return cached }
            var raw = ""
            var explicitTones = 0
            var supported = false
            for index in start..<min(start + 8, characters.count) {
                let key = String(characters[index])
                guard let symbol = SessionCtl.bopomofoMap[key] else { break }
                raw += key
                if SessionCtl.isToneMarkSymbol(symbol) { explicitTones += 1 }
                guard explicitTones == 2 else { continue }
                var state = UnifiedCompositionState()
                CompositionLanguageRegistry.primary.feed(token: raw, state: &state)
                let reading = state.allReadings.joined()
                supported = state.allReadings.count == 2 && state.currentReading.isEmpty
                    && weights[reading]?.contains(where: { $0.key.count == 2 && $0.value >= 20 }) == true
                break
            }
            nextWordSupport[start] = supported
            return supported
        }
        for match in coverageCandidates {
            let coverage = match.coverage
            let end = coverage.end
            if match.isExact, end - coverage.start >= 5,
               completeSpans.contains(coverage.start..<(end - 1)),
               followedByAttestedWord(at: end - 1), !followedByAttestedWord(at: end) { continue }
            guard coverage.end - coverage.start >= 4 || acceptsShortWord(coverage),
                  hasValidFollowingBoundary(coverage.end) else { continue }
            candidatesByStart[coverage.start, default: []].append(match)
        }

        // 每個位置只保存分數、覆蓋長度與下一條邊，最後回溯一次完整路徑。
        // 平手仍依序比較覆蓋長度與片段數，完全相同時保留原先選擇。
        var scores = Array(repeating: 0.0, count: characters.count + 1)
        var coveredLengths = Array(repeating: 0, count: scores.count)
        var counts = coveredLengths
        var choices: [RawSpanCoverage?] = Array(repeating: nil, count: characters.count)
        for index in characters.indices.reversed() {
            scores[index] = scores[index + 1]
            coveredLengths[index] = coveredLengths[index + 1]
            counts[index] = counts[index + 1]
            for match in candidatesByStart[index] ?? [] {
                let coverage = match.coverage
                let length = coverage.end - coverage.start
                let score = match.selectionScore + scores[coverage.end]
                let covered = length + coveredLengths[coverage.end]
                let count = 1 + counts[coverage.end]
                if score > scores[index]
                    || (score == scores[index] && covered > coveredLengths[index])
                    || (score == scores[index] && covered == coveredLengths[index] && count < counts[index]) {
                    scores[index] = score
                    coveredLengths[index] = covered
                    counts[index] = count
                    choices[index] = coverage
                }
            }
        }
        var result: [RawSpanCoverage] = []
        result.reserveCapacity(counts[0])
        var index = 0
        while index < characters.count {
            if let coverage = choices[index] {
                result.append(coverage)
                index = coverage.end
            } else { index += 1 }
        }
        return result
    }

    private static func cachedEnglishCoverageCandidates(
        in rawBuffer: String,
        englishTargetID: String
    ) -> [EnglishMatch] {
        if let cached = englishCoverageCandidateCache.value(for: rawBuffer) {
            return cached
        }
        let previousBuffer = String(rawBuffer.dropLast())
        let previousCandidates = englishCoverageCandidateCache.value(for: previousBuffer)

        let characters = Array(rawBuffer)
        // Exact spans remain valid when the buffer grows. A provisional span
        // is only valid at the current tail and must not be inherited by the
        // next prefix, or `veryw` can remain locked after `w...` becomes Chinese.
        // 精確命中屬於原始鍵序，顯示名稱可能包含空格或不同拼字。
        var result = previousCandidates?.filter(\.isExact) ?? []
        if previousCandidates != nil {
            // 新字元只會建立以目前結尾的候選。遇到非英文字母即可停止。
            let end = characters.count
            if end >= 2, characters[end - 1].isASCII, characters[end - 1].isLetter {
                for start in stride(from: end - 2, through: 0, by: -1) {
                    guard characters[start].isASCII, characters[start].isLetter else { break }
                    if let outcome = englishCoverageScanOutcome(characters: characters, start: start,
                        end: end, englishTargetID: englishTargetID), let match = outcome.match {
                        result.append(match)
                    }
                }
            }
        } else if characters.count >= 2 {
            for start in 0..<(characters.count - 1) where characters[start].isASCII && characters[start].isLetter {
                for end in (start + 2)...characters.count {
                    guard let outcome = englishCoverageScanOutcome(characters: characters, start: start,
                        end: end, englishTargetID: englishTargetID) else { break }
                    if let match = outcome.match { result.append(match) }
                    if !outcome.canContinue { break }
                }
            }
        }

        englishCoverageCandidateCache.store(result, for: rawBuffer)
        return result
    }

    /// Returns exact English spans already collected by the incremental
    /// coverage cache. MixedMergeSupport used to scan every start/end pair a
    /// second time just to populate candidate metadata, making each new key in
    /// a long sentence repeat O(n²) dictionary lookups.
    static func detectedEnglishCandidates(in rawBuffer: String) -> [(rawStart: Int, rawEnd: Int, text: String)] {
        guard let englishTargetID = CompositionLanguageRegistry.targets.first(where: { $0.id == "english-ime" })?.id else {
            return []
        }
        let coverages = cachedEnglishCoverageCandidates(
            in: rawBuffer,
            englishTargetID: englishTargetID
        )
        // 每個起訖位置只掃描一次，增量路徑也只追加新終點。
        return coverages.compactMap { match in
            let span = match.coverage
            return match.isExact ? (span.start, span.end, span.text) : nil
        }
    }

    private static func englishCoverageScanOutcome(
        characters: [Character],
        start: Int,
        end: Int,
        englishTargetID: String
    ) -> (match: EnglishMatch?, canContinue: Bool)? {
        guard start >= 0, end <= characters.count, end - start >= 2 else { return nil }
        let token = String(characters[start..<end])
        guard token.utf8.allSatisfy(isLetterKey) else { return nil }
        let exact = (end - start >= 4 || EnglishIMEEngine.mixedEnglishSupportsShortToken(token))
            ? EnglishIMEEngine.mixedEnglishEvidence(for: token) : nil
        let isStablePrefix = exact == nil
            && end == characters.count
            && isStableWholeEnglishPrefix(token)
        let englishText = exact?.surface ?? (isStablePrefix ? token : nil)
        let coverage = englishText.map { text -> RawSpanCoverage in
            let length = end - start
            return RawSpanCoverage(
                targetID: englishTargetID,
                start: start,
                end: end,
                text: text,
                score: (isStablePrefix ? 180_000 : 200_000) * Double(length)
                    + Double(length * length * 100)
            )
        }
        let canContinue = exact != nil
            || isStablePrefix
            || EnglishIMEEngine.canExtendMixedEnglishToken(token)
        let match = coverage.map { span -> EnglishMatch in
            // 匯入別名的權重也參與邊界比較，避免罕見的長一鍵名稱吞掉中文聲母。
            let length = end - start
            let confidence = sqrt(Double(max(1, exact?.weight ?? 600)) / 600)
            let words = span.text.split(separator: " ")
            let coverageLength = words.count > 1 && words.joined().lowercased() == token.lowercased()
                ? words.reduce(0) { $0 + $1.count * $1.count } - (words.count - 1) : length * length
            return (span, !isStablePrefix, Double(coverageLength) * min(1, confidence))
        }
        return (match, canContinue)
    }

    private static func buildFixedPrimaryCoverages(
        from segments: [ComposedSegment],
        rawBufferLength: Int,
        activeRawStart: Int?,
        state: UnifiedCompositionState,
        primaryTargetID: String,
        primaryLanguageID: String
    ) -> [RawSpanCoverage] {
        guard rawBufferLength > 0, let activeRawStart else { return [] }
        var result: [RawSpanCoverage] = []
        for segment in segments {
            let key = CompositionSegmentKey(start: segment.start, length: segment.length, reading: segment.reading)
            guard segment.languageID == primaryLanguageID,
                  let span = state.inputSpan(for: key),
                  span.start >= activeRawStart, span.end <= activeRawStart + rawBufferLength,
                  span.end > span.start,
                  !segment.value.unicodeScalars.contains(where: { bopomofoGarbageSet.contains($0) }) else { continue }
            result.append(RawSpanCoverage(targetID: primaryTargetID,
                start: span.start - activeRawStart, end: span.end - activeRawStart,
                text: segment.value, score: 100_000 + Double((span.end - span.start) * 100)))
        }
        return result
    }

    private static func materialize(
        merge: RawSpanMergeResult,
        rawBuffer: String,
        primaryTargetID: String,
        primaryBehavior: CompositionLanguageBehavior
    ) -> UnifiedCompositionState {
        let chars = Array(rawBuffer)
        var readings: [String] = []
        var sourceInputs: [String] = []
        var overrides: [CompositionSegmentKey: String] = [:]
        var lockedKeys = Set<CompositionSegmentKey>()
        var previousTargetID: String?

        for coverage in merge.coverages {
            if let previousTargetID {
                let currentIsSecondary = coverage.targetID != primaryTargetID
                let previousIsSecondary = previousTargetID != primaryTargetID
                if currentIsSecondary || previousIsSecondary {
                    let index = readings.count
                    readings.append(" ")
                    sourceInputs.append("")
                    let key = CompositionSegmentKey(start: index, length: 1, reading: " ")
                    overrides[key] = " "
                    lockedKeys.insert(key)
                }
            }
            previousTargetID = coverage.targetID

            if coverage.targetID != primaryTargetID {
                let index = readings.count
                let typed = String(chars[coverage.start..<coverage.end])
                // 別名可能是另一個名稱。句子裡保留使用者打的字，正式名稱仍列在候選窗。
                let text = merge.coverages.count == 1 || EnglishIMEEngine.hasSameLetters(typed, coverage.text)
                    ? coverage.text : typed
                readings.append(text)
                sourceInputs.append(typed)
                let key = CompositionSegmentKey(start: index, length: 1, reading: text)
                overrides[key] = text
                lockedKeys.insert(key)
                continue
            }

            let rawSlice = String(chars[coverage.start..<coverage.end])
            var primaryState = UnifiedCompositionState()
            primaryBehavior.feed(token: rawSlice, state: &primaryState)
            if !primaryState.currentReading.isEmpty {
                primaryBehavior.feed(token: "<space>", state: &primaryState)
            }
            let materializedReadings = primaryState.allReadings
            // 中文覆蓋只決定鍵位與語言邊界。相鄰片段還原後一起分詞，
            // 以免中途辨識出的短詞提前鎖住下一音節。
            readings.append(contentsOf: materializedReadings)
            sourceInputs.append(contentsOf: primaryState.sourceInputs)
        }

        return UnifiedCompositionState(
            readings: readings,
            trailingReadings: [],
            currentReading: "",
            compositionCursorIndex: readings.count,
            rawReadingSymbols: readings.joined().map { String($0) },
            selectedCandidateIndex: 0,
            segmentOverrides: overrides,
            explicitLockedKeys: [],
            automaticLockedKeys: lockedKeys,
            readingRawInputs: sourceInputs
        )
    }
}

enum MixedMergeSupport {
    private static let lock = NSLock()
    private static let capacity = 64
    private static var cache: [String: MixedMergeAnalysis] = [:]
    private static var cacheOrder: [String] = []

    private static func cacheKey(
        rawBuffer: String,
        primaryTargetID: String,
        fixedPrimaryCoverages: [RawSpanCoverage],
        preferIncrementalTailOptimization: Bool
    ) -> String {
        let fixedSignature = fixedPrimaryCoverages
            .sorted {
                if $0.start != $1.start { return $0.start < $1.start }
                if $0.end != $1.end { return $0.end < $1.end }
                if $0.targetID != $1.targetID { return $0.targetID < $1.targetID }
                return $0.text < $1.text
            }
            .map { "\($0.targetID):\($0.start)-\($0.end)=\($0.text)" }
            .joined(separator: "|")
        return [primaryTargetID, rawBuffer, preferIncrementalTailOptimization ? "incremental" : "full", fixedSignature]
            .joined(separator: "\u{1E}")
    }

    static func analyze(
        rawBuffer: String,
        primaryTargetID: String,
        fixedPrimaryCoverages: [RawSpanCoverage] = [],
        preferIncrementalTailOptimization: Bool = false
    ) -> MixedMergeAnalysis {
        profileRuntime("mixedMerge.analyze", details: "buffer_len=\(rawBuffer.count)") {
            let cacheKey = cacheKey(
                rawBuffer: rawBuffer,
                primaryTargetID: primaryTargetID,
                fixedPrimaryCoverages: fixedPrimaryCoverages,
                preferIncrementalTailOptimization: preferIncrementalTailOptimization
            )
            lock.lock()
            if let cached = cache[cacheKey] {
                cacheOrder.removeAll { $0 == cacheKey }
                cacheOrder.append(cacheKey)
                lock.unlock()
                return profileRuntime("mixedMerge.cacheHit", details: "buffer_len=\(rawBuffer.count)") {
                    cached
                }
            }
            lock.unlock()

            let merge = profileRuntime("mixedMerge.mergeSpanCoverages", details: "buffer_len=\(rawBuffer.count)") {
                UnifiedCompositionEngine.mergeSpanCoverages(
                    for: rawBuffer,
                    fixedCoverages: fixedPrimaryCoverages,
                    preferIncrementalTailOptimization: preferIncrementalTailOptimization
                )
            }
            let englishScan = profileRuntime("mixedMerge.englishSpanScan", details: "buffer_len=\(rawBuffer.count)") {
                let detected = MixedCompositionResolver.detectedEnglishCandidates(in: rawBuffer)
                let seen = Set(detected.map { "\($0.rawStart):\($0.rawEnd):\($0.text)" })
                return (seen, detected)
            }

            let bufferLength = rawBuffer.count
            var seenEnglish = englishScan.0
            var detectedEnglishCandidates = englishScan.1
            for candidate in merge.coverages
                .filter({ $0.targetID != primaryTargetID && $0.start == 0 && $0.end == bufferLength })
                .map(\.text)
            {
                let key = "0:\(bufferLength):\(candidate)"
                if seenEnglish.insert(key).inserted {
                    detectedEnglishCandidates.append((rawStart: 0, rawEnd: bufferLength, text: candidate))
                }
            }

            let analysis = MixedMergeAnalysis(
                merge: merge,
                detectedEnglishCandidates: detectedEnglishCandidates
            )

            lock.lock()
            cache[cacheKey] = analysis
            cacheOrder.removeAll { $0 == cacheKey }
            cacheOrder.append(cacheKey)
            while cacheOrder.count > capacity {
                let evicted = cacheOrder.removeFirst()
                cache.removeValue(forKey: evicted)
            }
            lock.unlock()
            return analysis
        }
    }
}
