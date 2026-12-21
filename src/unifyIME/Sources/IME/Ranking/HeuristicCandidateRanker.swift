import Foundation

struct HeuristicCandidateRanker: UnifiedCandidateRanker {
    private static let phraseStats = LexiconStore.loadPhraseContextStats()
    // 絕大部分讀音只有一種跨度，共用索引以免為每一筆詞另外配置字典。
    private struct Span: Hashable {
        let reading: String
        let length: Int
    }

    private static let spanCalibration: [Span: Double] = {
        // 每個詞形只計一次，異讀不能重複增加字的背景頻率。
        let words = phraseStats.surfaceWeights.filter {
            $0.value > 0 && (2...8).contains($0.key.count) && LexiconStore.isDisplayableCandidate($0.key)
        }
        var characters: [Character: Double] = [:]
        var wordMass = 0.0
        var characterMass = 0.0
        for (word, weight) in words {
            wordMass += weight
            for character in word {
                characters[character, default: 0] += weight
                characterMass += weight
            }
        }
        guard wordMass > 0, characterMass > 0 else { return [:] }
        var result = [Span: Double](minimumCapacity: words.count)
        for (reading, candidates) in phraseStats.readingSurfaceWeights {
            var references: [Int: (String, Double)] = [:]
            for (word, weight) in candidates where weight > 0 && words[word] != nil {
                let length = word.count
                if let current = references[length],
                   current.1 > weight || (current.1 == weight && current.0 < word) { continue }
                references[length] = (word, weight)
            }
            for (length, reference) in references {
                let (word, weight) = reference
                // 詞的觀察機率，相對於各字獨立出現的機率；保留負證據。
                let independent = word.reduce(0.0) { total, character in
                    total + log((characters[character] ?? 1) / characterMass)
                }
                let association = (log(weight / wordMass) - independent) * 120
                let bound = 500.0 * Double(length - 1)
                var evidence = min(bound, max(-bound, association)) * weight / (weight + 1)
                if let spoken = ChineseUsageContext.association(for: word), spoken > evidence {
                    // 詞形語料補足稀少讀音的證據。讀音本身的觀測愈多，補正愈小。
                    evidence += (spoken - evidence) / (1 + sqrt(weight))
                }
                let referenceCorpus = min(log10(weight + 1) * 120, 500) * Double(length)
                // 相同讀音與跨度扣除同一基準，同音候選分差不變。
                result[Span(reading: reading, length: length)] = evidence - referenceCorpus
            }
        }
        return result
    }()

    func score(unit: CandidateUnit, context: CandidateSelectionContext) -> Double {
        let count = UserFrequencyStore.frequency(languageID: unit.languageID,
            reading: unit.readingOrToken, surface: unit.surface)
        let preference = PersonalVocabularyStore.bonus(language: unit.languageID,
            reading: unit.readingOrToken, surface: unit.surface)
        return score(unit: unit, count: count, preference: preference, context: context,
                     neighbors: ChineseUsageContext.Neighbors(context))
    }

    func scores(units: [CandidateUnit], context: CandidateSelectionContext) -> [Double] {
        guard let first = units.first else { return [] }
        // 分詞及候選窗通常整批同音。查一次使用紀錄與個人詞庫，省去逐字建立兩層索引。
        guard units.allSatisfy({ $0.languageID == first.languageID && $0.readingOrToken == first.readingOrToken })
        else { return units.map { score(unit: $0, context: context) } }
        let counts = UserFrequencyStore.frequencyMap(languageID: first.languageID, reading: first.readingOrToken)
        let preferences: [String: Int] = first.languageID == "zh-Hant"
            ? PersonalVocabularyStore.entries(reading: first.readingOrToken).reduce(into: [:]) {
                $0[$1.surface] = $1.priority
            } : [:]
        let neighbors = ChineseUsageContext.Neighbors(context)
        return units.map { unit in
            score(unit: unit, count: counts[unit.surface] ?? 0,
                  preference: Double(preferences[unit.surface] ?? 0), context: context, neighbors: neighbors)
        }
    }

    private func score(unit: CandidateUnit, count: Int, preference: Double, context: CandidateSelectionContext,
                       neighbors: ChineseUsageContext.Neighbors?) -> Double {
        // 單字的累計選取次數不含相鄰詞。句中只讓它提供一級名次的加分，
        // 單獨選字與整詞學習仍可反映累計次數。
        let learnedSingleInSentence = unit.languageID == "zh-Hant" && unit.spanLength == 1
            && context.allTokens.count > 1
        let maxUsageBonus = learnedSingleInSentence ? 40.0 : 400.0
        let usageBonus = min(log2(Double(count) + 1) * 40, maxUsageBonus)
        // 語料證據按涵蓋字數計入，避免每多切一個詞就多領固定獎勵。
        // 同音排序只在此計分，呼叫端不得再加使用紀錄或個人偏好。
        let lexiconReading = unit.lexiconReading ?? unit.readingOrToken
        // 單音節不套用整詞權重，略過重複的整詞表查詢。
        let phraseWeight = unit.spanLength > 1
            ? Self.phraseStats.readingSurfaceWeights[lexiconReading]?[unit.surface] : nil
        let weight = phraseWeight ?? 0
        let matchesSpan = unit.languageID == "zh-Hant" && unit.surface.count == unit.spanLength
        // 只有擴充詞庫收錄、沒有詞頻的詞，順位先驗退一席。保留候選及選取學習。
        let supplemental = matchesSpan && unit.spanLength > 1 && phraseWeight == 0
            && !LexiconStore.isInCommonMap(reading: lexiconReading, surface: unit.surface)
        let rank = Double(max(0, unit.baseRank)) + (supplemental ? 1 : 0)
        let rankPenalty = min(log2(rank + 1) * 40, 240)
        let corpusBonus = matchesSpan
            && unit.spanLength > 1 && weight.isFinite && weight > 0
            ? min(log10(weight + 1.0) * 120.0, 500.0) * Double(unit.spanLength) : 0.0
        let calibration = matchesSpan && unit.spanLength > 1
            ? Self.spanCalibration[Span(reading: lexiconReading, length: unit.spanLength)] ?? 0 : 0
        // 每補出一個聲調均有成本，不能把近似整詞當成精確讀音命中。
        let toneCost = Double(unit.inferredToneCount) * 120.0
        // 補調另承擔低頻語料的不確定性；上界與分詞結合度相同，
        // 隨觀察量增加而下降，避免少見詞只因結合度高便改掉正常單字。
        let uncertainty = unit.inferredToneCount > 0
            ? 500.0 * Double(max(0, unit.spanLength - 1)) / sqrt(max(0, weight) + 1.0) : 0.0
        var usageContext = 0.0
        if matchesSpan, let reference = context.referenceSurface {
            if unit.spanLength == 1 {
                usageContext = ChineseUsageContext.adjustment(for: unit.surface, relativeTo: reference,
                    left: context.precedingValues.last, right: context.followingValue,
                    unknownCompound: context.unknownCompound)
                let localRole = ChineseUsageContext.contextualRoleBonus(for: unit.surface, relativeTo: reference,
                    left: context.precedingValues.last, right: context.followingValue)
                usageContext = max(usageContext, localRole)
                // 同一音節只取最強的上下文證據，以免把詞性和相鄰詞頻重複加分。
                if unit.surface != reference, unit.baseRank < 11, unit.inferredToneCount == 0,
                   let neighbors {
                    usageContext = max(usageContext, neighbors.bonus(for: unit.surface))
                }
            } else if unit.surface != reference, let association = ChineseUsageContext.association(for: unit.surface) {
                // 同音、同跨度才比較日常詞的結合度，保留人名及專詞的明確選取。
                let baseline = max(0, ChineseUsageContext.association(for: reference) ?? 0)
                usageContext = min(120, max(0, (association - baseline) / 3))
            }
        }
        let menuBonus = context.usesMenuFrequency && matchesSpan
            ? ChineseUsageContext.menuFrequencyBonus(for: unit.surface) : 0
        return usageContext + corpusBonus + calibration + usageBonus + preference + menuBonus - rankPenalty - toneCost - uncertainty
    }
}
