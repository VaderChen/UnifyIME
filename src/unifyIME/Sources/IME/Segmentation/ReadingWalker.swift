import Foundation

struct ReadingWalker {
    let lexicon: LexiconStore
    let ranker: UnifiedCandidateRanker
    let languageID: String
    let pathRanker: UnifiedCandidateRanker

    // 兩階段的評分角色明確分開，可分別注入；ranker 負責上下文選詞。
    init(lexicon: LexiconStore, ranker: UnifiedCandidateRanker, languageID: String,
         pathRanker: UnifiedCandidateRanker = HeuristicCandidateRanker()) {
        self.lexicon = lexicon
        self.ranker = ranker
        self.languageID = languageID
        self.pathRanker = pathRanker
    }

    struct ScoredEdge {
        let segment: ComposedSegment
        let score: Double
    }

    // 實際組字與離線評估共用候選資格及分詞邊分數。
    func scoredEdges(_ tokens: [InputToken], start: Int, maxSpanLength: Int = 8,
                     allowToneCompletion: Bool = true) -> [ScoredEdge] {
        var edges: [ScoredEdge] = []
        forEachScoredEdge(tokens, start: start, maxSpanLength: maxSpanLength,
                         allowToneCompletion: allowToneCompletion) { edges.append($0) }
        return edges
    }

    // 即時分詞直接消費邊，不建立只遍歷一次的完整候選邊陣列。
    private func forEachScoredEdge(_ tokens: [InputToken], start: Int, maxSpanLength: Int,
                                  allowToneCompletion: Bool, bestPerSpan: Bool = false,
                                  visit: (ScoredEdge) -> Void) {
        guard tokens.indices.contains(start), maxSpanLength > 0 else { return }
        var combined = ""
        var readings: [String] = []
        readings.reserveCapacity(min(maxSpanLength, 8))
        for end in start..<min(tokens.count, start + min(maxSpanLength, 8)) {
            combined += tokens[end].rawValue
            let length = end - start + 1
            readings.append(tokens[end].rawValue)
            let matches = lexicon.compositionMatches(readings: readings, combinedReading: combined,
                                                     allowToneCompletion: allowToneCompletion)
            if matches.isEmpty {
                if length == 1 {
                    let recalled = lexicon.resolveCandidates(for: combined)
                    let segment = ComposedSegment(languageID: languageID, reading: combined,
                        value: recalled.first.flatMap { $0 == combined ? nil : $0 }
                            ?? MixedSegmentation.commonCharacter(forToneless: combined) ?? combined,
                        start: start, length: 1, rawLength: max(1, combined.count))
                    visit(ScoredEdge(segment: segment, score: -4000.0))
                }
                continue
            }
            // 首輪單音節的右文、詞形結合度及補調成本皆為零。沒有學習紀錄
            // 或個人詞彙時，第一候選零分，後面只會因順位扣分。
            if bestPerSpan, length == 1, languageID == "zh-Hant", pathRanker is HeuristicCandidateRanker,
               let first = matches.first, first.inferredToneCount == 0,
               !UserFrequencyStore.hasSelections(languageID: languageID, reading: combined),
               PersonalVocabularyStore.entries(reading: combined).isEmpty {
                let segment = ComposedSegment(languageID: languageID, reading: combined, value: first.surface,
                    start: start, length: 1, rawLength: max(1, combined.count))
                visit(ScoredEdge(segment: segment, score: 0))
                continue
            }
            guard let input = CandidateScoringInput.make(matches: matches, tokens: tokens,
                start: start, length: length, precedingValues: []) else { continue }
            let units = input.units
            let scores = pathRanker.scores(units: units, context: input.context)
            let rawCount = max(1, combined.count)
            func emit(_ unit: CandidateUnit, _ score: Double) {
                let segment = ComposedSegment(languageID: languageID, reading: combined,
                    value: unit.surface, start: start, length: length, rawLength: rawCount)
                visit(ScoredEdge(segment: segment, score: score))
            }
            if bestPerSpan {
                // 同起點、同跨度的候選共用後續路徑。只保留最高分，平手沿用詞庫原順序。
                var best = -Double.infinity
                var winner: Int?
                for index in scores.indices where scores[index].isFinite && scores[index] > best {
                    best = scores[index]
                    winner = index
                }
                if let winner { emit(units[winner], best) }
            } else {
                for (unit, score) in zip(units, scores) where score.isFinite { emit(unit, score) }
            }
        }
    }

    func resolveWalk(_ tokens: [InputToken]) -> [ComposedSegment] {
        guard !tokens.isEmpty else { return [] }
        let original = resolveLexicalWalk(tokens)
        guard let proposal = ChineseCharacterContext.decode(tokens, walker: self) else { return original }
        return ChineseCharacterContext.preferred(proposal, over: original)
    }

    private func resolveLexicalWalk(_ tokens: [InputToken]) -> [ComposedSegment] {
        func path(in range: Range<Int>, allowToneCompletion: Bool) -> [ComposedSegment] {
            var bestScores = Array(repeating: -Double.infinity, count: range.count + 1)
            var bestCounts = Array(repeating: Int.max, count: range.count + 1)
            var bestSegments: [ComposedSegment?] = Array(repeating: nil, count: range.count)
            bestCounts[range.count] = 0
            bestScores[range.count] = 0
            for start in range.reversed() {
                let local = start - range.lowerBound
                forEachScoredEdge(tokens, start: start, maxSpanLength: range.upperBound - start,
                                 allowToneCompletion: allowToneCompletion,
                                 bestPerSpan: !isRuntimeTraceEnabled) { edge in
                    let next = local + edge.segment.length
                    let score = edge.score + bestScores[next]
                    guard bestScores[next].isFinite else { return }
                    let segmentCount = bestCounts[next] + 1
                    if score > bestScores[local] || (score == bestScores[local] && segmentCount < bestCounts[local]) {
                        bestScores[local] = score
                        bestCounts[local] = segmentCount
                        bestSegments[local] = edge.segment
                    }
                    if isRuntimeTraceEnabled {
                        appendRuntimeTrace("lattice.edge range=\(start)..<\(next + range.lowerBound) reading=\(edge.segment.reading) value=\(edge.segment.value) local=\(edge.score) suffix=\(bestScores[next]) total=\(score)")
                    }
                }
            }
            var result: [ComposedSegment] = []
            var cursor = 0
            while cursor < range.count, let segment = bestSegments[cursor] {
                result.append(segment)
                cursor += segment.length
            }
            return result
        }
        // 先保留精確分詞中的完整詞，補調僅限仍由單字組成的連續缺口。
        // 避免補救候選跨過合法詞界，例如把既有三字詞的末字拆給下一詞。
        let exact = path(in: 0..<tokens.count, allowToneCompletion: false)
        func canRecoverTone(at index: Int) -> Bool {
            let segment = exact[index]
            guard segment.length == 1 else { return false }
            guard index > 0, index + 1 < exact.count else { return true }
            // 精確音節已組成常見的助詞結構時，在助詞兩側保留原有詞界。
            return !ChineseUsageContext.isAttestedParticle(segment.value, after: exact[index - 1].value,
                before: exact[index + 1].value)
        }

        var result: [ComposedSegment] = []
        var index = 0
        while index < exact.count {
            guard canRecoverTone(at: index) else {
                result.append(exact[index])
                index += 1
                continue
            }
            let start = index
            index += 1
            while index < exact.count && canRecoverTone(at: index) { index += 1 }
            // 全部音節都已標調時，第二輪的候選與精確分詞相同。
            if index - start > 1 && exact[start..<index].contains(where: { !lexicon.containsToneMark($0.reading) }) {
                let range = exact[start].start..<(exact[index - 1].start + 1)
                result.append(contentsOf: path(in: range, allowToneCompletion: true))
            } else {
                result.append(contentsOf: exact[start..<index])
            }
        }
        // 分詞完成後固定跨度；只在同讀音詞內以已選左文做有界 AI 排序。
        var contextual: [ComposedSegment] = []
        var prefix: [String] = []
        for (index, segment) in result.enumerated() {
            let ranked = rankedCandidates(tokens, start: segment.start, length: segment.length,
                precedingValues: prefix, followingValue: index + 1 < result.count ? result[index + 1].value : nil, limit: 1)
            let value = ranked.first?.unit.surface ?? segment.value
            contextual.append(ComposedSegment(languageID: segment.languageID, reading: segment.reading,
                value: value, start: segment.start, length: segment.length, rawLength: segment.rawLength))
            prefix.append(value)
            if prefix.count > 3 { prefix.removeFirst() }
        }
        // 用各自實際左文重算完整路徑，局部改善不代表整句改善。
        if contextual == result { return result }
        guard let originalScore = scorePath(result, tokens: tokens),
              let proposedScore = scorePath(contextual, tokens: tokens),
              proposedScore > originalScore else { return result }
        return contextual
    }

    func rankedCandidates(_ tokens: [InputToken], start: Int, length: Int,
                          precedingValues: [String], followingValue: String? = nil,
                          limit: Int, forMenu: Bool = false, allowToneCompletion: Bool = true) -> [RankedCandidate] {
        guard var input = inputForSpan(tokens, start: start, length: length, precedingValues: precedingValues,
                                      followingValue: followingValue, allowToneCompletion: allowToneCompletion) else { return [] }
        input.context.usesMenuFrequency = forMenu
        return ranker.ranked(units: input.units, context: input.context, limit: limit)
    }

    func inputForSpan(_ tokens: [InputToken], start: Int, length: Int,
                      precedingValues: [String], followingValue: String? = nil,
                      allowToneCompletion: Bool = true) -> CandidateScoringInput? {
        guard start >= 0, length > 0, length <= 8, start <= tokens.count,
              length <= tokens.count - start else { return nil }
        let matches = lexicon.compositionMatches(readings: tokens[start..<(start + length)].map(\.rawValue),
                                                allowToneCompletion: allowToneCompletion)
        guard var input = CandidateScoringInput.make(matches: matches, tokens: tokens,
            start: start, length: length, precedingValues: precedingValues) else { return nil }
        input.context.followingValue = followingValue
        input.context.referenceSurface = input.units.first?.surface
        if length == 1 {
            // 無整詞的相鄰兩音節才使用獨立用字率；已有詞段尊重原詞頻。
            let before = precedingValues.last
            func isIsolatedHan(_ value: String?) -> Bool {
                guard let value else { return true }
                return value.count == 1 && value.unicodeScalars.allSatisfy(HanCharacter.contains)
            }
            if (before != nil || followingValue != nil), isIsolatedHan(before), isIsolatedHan(followingValue) {
                func lacksWord(at index: Int) -> Bool {
                    guard index >= 0, index + 1 < tokens.count else { return false }
                    let reading = tokens[index].rawValue + tokens[index + 1].rawValue
                    return lexicon.phraseCandidateMap[reading] == nil && lexicon.commonCharacterMap[reading] == nil
                }
                input.context.unknownCompound = (before == nil || lacksWord(at: start - 1))
                    && (followingValue == nil || lacksWord(at: start))
            }
        }
        return input
    }

    // 固定分詞路徑的上下文分數；離線比較亦使用相同局部座標及已選左文。
    func scorePath(_ segments: [ComposedSegment], tokens: [InputToken]) -> Double? {
        var cursor = 0
        var prefix: [String] = []
        var total = 0.0
        for (index, segment) in segments.enumerated() {
            guard segment.start == cursor, segment.length > 0,
                  segment.length <= tokens.count - cursor else { return nil }
            guard let input = inputForSpan(tokens, start: cursor,
                length: segment.length, precedingValues: prefix,
                followingValue: index + 1 < segments.count ? segments[index + 1].value : nil),
                  segment.reading == input.context.combinedToken,
                  segment.languageID == input.context.languageID else { return nil }
            let score: Double
            if let unit = input.units.first(where: { $0.surface == segment.value }) {
                score = ranker.score(unit: unit, context: input.context)
            } else if segment.length == 1, input.units.isEmpty,
                      segment.value == lexicon.resolveCandidates(for: segment.reading).first {
                score = -4000.0
            } else { return nil }
            guard score.isFinite else { return nil }
            total += score
            prefix.append(segment.value)
            if prefix.count > 3 { prefix.removeFirst() }
            cursor += segment.length
        }
        return cursor == tokens.count && total.isFinite ? total : nil
    }
}
