import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    static let bopomofoMap: [String: String] = [
        "1": "ㄅ", "q": "ㄆ", "a": "ㄇ", "z": "ㄈ",
        "2": "ㄉ", "w": "ㄊ", "s": "ㄋ", "x": "ㄌ",
        "e": "ㄍ", "d": "ㄎ", "c": "ㄏ",
        "r": "ㄐ", "f": "ㄑ", "v": "ㄒ",
        "5": "ㄓ", "t": "ㄔ", "g": "ㄕ", "b": "ㄖ",
        "y": "ㄗ", "h": "ㄘ", "n": "ㄙ",
        "u": "ㄧ", "j": "ㄨ", "m": "ㄩ",
        "8": "ㄚ", "i": "ㄛ", "k": "ㄜ", ",": "ㄝ",
        "9": "ㄞ", "o": "ㄟ", "l": "ㄠ", ".": "ㄡ",
        "0": "ㄢ", "p": "ㄣ", ";": "ㄤ", "/": "ㄥ",
        "-": "ㄦ",
        "3": "ˇ", "4": "ˋ", "6": "ˊ", "7": "˙"
    ]
    static let directPunctuationMap: [String: String] = [
        "?": "？",
        "!": "！",
        "@": "＠",
        "#": "＃",
        "$": "＄",
        "%": "％",
        "^": "＾",
        "&": "＆",
        "*": "＊",
        ":": "：",
        ";": "；",
        "(": "（",
        ")": "）",
        "[": "「",
        "]": "」",
        "{": "『",
        "}": "』",
        "<": "，",
        ">": "。",
        "\"": "、",
        "'": "、",
        "\\": "、"
    ]
    static let overrideCharacterMap: [String: [String]] = LexiconStore.validatedOverrides([
        "ㄋㄧˇ": ["你"],
        "ㄨㄛˇ": ["我"],
        "ㄊㄚ": ["他"],
        "ㄊㄚˇ": ["塔"],
        "ㄕˋ": ["是", "試"],
        "ㄕˋㄕˋ": ["試試"],
        "ㄒㄧㄣ": ["新", "心"],
        "ㄅㄨˋ": ["不"],
        "ㄧ": ["一"],
        "ㄦˋ": ["二"],
        "ㄙˋ": ["四"],
        "ㄨˋ": ["物"],
        "ㄨˇ": ["五"],
        "ㄌㄧㄡˋ": ["六"],
        "ㄑㄧ": ["七"],
        "ㄑㄧˋ": ["氣"],
        "ㄅㄚ": ["八"],
        "ㄐㄧㄡˇ": ["九"],
        "ㄌㄜ˙": ["了"],
        "ㄗㄞˋ": ["在"],
        "ㄗㄞˋㄘㄜˋㄕˋㄧㄒㄧㄚˋ": ["再測試一下"],
        "ㄗㄞˋㄏㄨㄟˊㄌㄞˊ": ["再回來"],
        "ㄗㄞˋㄧˋㄑㄧˇ": ["再一起"],
        "ㄧㄡˇ": ["有"],
        "ㄓㄨㄥ": ["中"],
        "ㄓㄨㄥㄨㄣˊ": ["中文"],
        "ㄓㄨㄥㄍㄨㄛˊ": ["中國"],
        "ㄒㄧㄢ": ["先"],
        "ㄒㄧㄢㄘㄜˋㄕˋㄧㄒㄧㄚˋ": ["先測試一下"],
        "ㄖㄣˊ": ["人"],
        "ㄉㄚˋ": ["大"],
        "ㄒㄧㄠˇ": ["小"],
        "ㄊㄧㄢ": ["天"],
        "ㄐㄧㄣㄊㄧㄢ": ["今天"],
        "ㄇㄧㄥˊㄊㄧㄢ": ["明天"],
        "ㄐㄧㄠˇ": ["較", "角", "腳"],
        "ㄉㄧˋ": ["地"],
        "ㄕㄤˋ": ["上"],
        "ㄓㄥˋ": ["正", "鄭"],
        "ㄓㄥ": ["正"],
        "ㄒㄧㄚˋ": ["下"],
        "ㄌㄞˊ": ["來"],
        "ㄑㄩˋ": ["去"],
        "ㄎㄢˋ": ["看"],
        "ㄎㄢ": ["看"],
        "ㄏㄠˇ": ["好"],
        "ㄏㄠˇㄇㄚ˙": ["好嗎"],
        "ㄏㄠˇㄉㄜ˙": ["好的"],
        "ㄇㄚ˙": ["嗎"],
        "ㄇㄚ": ["嗎"],
        "ㄇㄚˇ": ["嗎", "馬"],
        "ㄅㄚˇ": ["把"],
        "ㄅㄚˋ": ["把", "罷"],
        "ㄦˊㄅㄨˊㄕˋㄧㄡˇ": ["而不是有"],
        "ㄋㄜ˙": ["呢"],
        "ㄋㄜ": ["呢"],
        "ㄏㄜˊ": ["和"],
        "ㄇㄣˊ": ["們"],
        "ㄓㄜˋ": ["這"],
        "ㄓㄜˋㄍㄜ˙": ["這個"],
        "ㄋㄚˋ": ["那"],
        "ㄋㄚ": ["那"],
        "ㄋㄚˋㄍㄜ˙": ["那個"],
        "ㄕㄣˊ": ["什"],
        "ㄇㄜ˙": ["麼"],
        "ㄕㄣˊㄇㄜ˙": ["什麼"],
        "ㄅㄧㄢˋ": ["變", "便"],
        "ㄒㄧㄝˇ": ["寫"],
        "ㄒㄧㄝˇㄗˋ": ["寫字"],
        "ㄉㄚˇ": ["打"],
        "ㄉㄚˇㄗˋ": ["打字"],
        "ㄗˋ": ["字"],
        "ㄘㄜˋ": ["測"],
        "ㄕˋㄐㄧㄝˋ": ["世界"],
        "ㄘㄜˋㄕˋㄧㄒㄧㄚˋ": ["測試一下"],
        "ㄉㄥˇㄧˊㄒㄧㄚˋ": ["等一下"],
        "ㄘㄜˋㄕˋㄅㄚ˙": ["測試吧"],
        "ㄉㄨㄛㄘㄜˋㄕˋㄅㄚ˙": ["多測試吧"],
        "ㄑㄧㄥˇ": ["請"],
        "ㄑㄧㄥˇㄅㄤ": ["請幫"],
        "ㄓˊㄐㄧㄝㄅㄚˋ": ["直接把"],
        "ㄍㄟˇ": ["給"],
        "ㄒㄧㄢㄍㄟˇ": ["先給"],
        "ㄏㄨㄛˋㄌㄢˊㄎㄨㄤˋ": ["和藍框"],
        "ㄧㄡˇㄙㄨㄛˇㄉㄧˋ": ["有所的"],
        "ㄨㄛˇㄧㄠˋㄗㄞˋ": ["我要再"],
        "ㄌㄢˊㄎㄨㄤ": ["藍框"],
        "ㄩˋㄗㄨㄟˋㄏㄡˋ": ["與最後"],
        "ㄉㄧˋㄨㄣˊㄗˋ": ["的文字"],
        "ㄗㄞˋㄔㄨㄒㄧㄢˋ": ["再出現"],
        "ㄅㄧㄝˊㄉㄜ˙ㄗˋ": ["別的字"],
        "ㄧˋㄒㄧㄝ": ["一些"],
        "ㄧㄒㄧㄝ": ["一些"],
        "ㄐㄧㄚㄖㄨˋㄧㄒㄧㄝ": ["加入一些"],
        "ㄗㄞˋㄐㄧㄚㄖㄨˋㄧㄒㄧㄝ": ["再加入一些"],
        "ㄗㄞˋㄐㄧㄚㄖㄨˋ": ["再加入"],
        "ㄧㄐㄩˋ": ["一句"],
        "ㄔㄤˊㄐㄩˋ": ["長句"],
        "ㄩˋㄊㄧˊㄐㄧㄠ": ["與提交"],
        "ㄒㄧㄝˋ": ["謝"],
        "ㄉㄨㄟˋ": ["對"],
        "ㄎㄜˇㄧˇ": ["可以"],
        "ㄧㄠˋ": ["要"],
        "ㄒㄧㄤˇ": ["想"],
        "ㄔ": ["吃"],
        "ㄏㄜ": ["喝"],
        "ㄕㄨㄟˇ": ["水"],
        "ㄈㄢˋ": ["飯"],
        "ㄒㄩㄝˊ": ["學"],
        "ㄒㄩㄝˊㄒㄧˊ": ["學習"],
        "ㄍㄨㄥ": ["工"],
        "ㄍㄨㄥㄗㄨㄛˋ": ["工作"],
        "ㄏㄨㄟˋ": ["會"],
        "ㄎㄞ": ["開"],
        "ㄍㄨㄢ": ["關"],
        "ㄎㄞㄇㄣˊ": ["開門"],
        "ㄍㄨㄢㄇㄣˊ": ["關門"],
        "ㄔㄜ": ["車"],
        "ㄐㄧㄚ": ["家"],
        "ㄏㄨㄟˊㄐㄧㄚ": ["回家"],
        "ㄒㄧㄚˋㄅㄢ": ["下班"],
        "ㄌㄠˇㄕ": ["老師"],
        "ㄒㄩㄝˊㄕㄥ": ["學生"],
        "ㄆㄥˊㄧㄡˇ": ["朋友"],
        "ㄉㄧㄢˋㄋㄠˇ": ["電腦"],
        "ㄕㄡˇㄐㄧ": ["手機"],
        "ㄌㄢˊ": ["藍", "籃"],
        "ㄨㄤˇㄌㄨˋ": ["網路"],
        "ㄔㄥˊㄍㄨㄥ": ["成功"],
        "ㄏㄨㄢㄧㄥˊ": ["歡迎"],
        "ㄘㄜˋㄕˋ": ["測試"],
        "ㄐㄧㄡˋ": ["就"],
        "ㄐㄧㄡˋㄓˊㄐㄧㄝ": ["就直接"],
        "ㄏㄨㄚˋㄇㄧㄢˋ": ["畫面", "畫麵"],
        "ㄕˊ": ["時"],
        "ㄌㄧㄢˊㄒㄩˋ": ["連續"],
        "ㄕㄨㄖㄨˋ": ["輸入"],
        "ㄕㄨㄖㄨˋㄕˊ": ["輸入時"],
        "ㄧㄠˋㄒㄧㄢ": ["要先"],
    ])
    static let protectedNumericReadings: Set<String> = [
        "ㄧ", "ㄧ˙", "ㄦˋ", "ㄙㄢ", "ㄙㄢ˙", "ㄙˋ", "ㄨˇ", "ㄌㄧㄡˋ", "ㄑㄧ", "ㄅㄚ", "ㄐㄧㄡˇ", "ㄌㄧㄥˊ"
    ]
    static let candidateRanker = CoreMLCandidateRanker()
    static let traditionalChineseProvider = TraditionalChineseProvider(
        overrideCharacterMap: overrideCharacterMap,
        ranker: candidateRanker
    )
    static let toneMarks = CharacterSet(charactersIn: "ˇˋˊ˙")
    static let initials = CharacterSet(charactersIn: "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙ")
    static let syllableStarters = CharacterSet(charactersIn: "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦ")
    static let medialSet = Set(["ㄧ", "ㄨ", "ㄩ"])
    static let finalSet = Set(["ㄚ", "ㄛ", "ㄜ", "ㄝ", "ㄞ", "ㄟ", "ㄠ", "ㄡ", "ㄢ", "ㄣ", "ㄤ", "ㄥ", "ㄦ"])
    static let syllabicInitialSet = Set(["ㄓ", "ㄔ", "ㄕ", "ㄖ", "ㄗ", "ㄘ", "ㄙ"])
    static let rawCommitPrintableSet = CharacterSet(charactersIn: "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-*/=.,?!:;()[]{}<>\"'\\`~@#$%^&_")
    static let numericPadAllowedSet = NumericKeypadInput.allowedCharacters
    static let allowedFinalsAfterMedial: [String: Set<String>] = [
        "ㄧ": Set(["ㄚ", "ㄛ", "ㄝ", "ㄠ", "ㄡ", "ㄢ", "ㄣ", "ㄤ", "ㄥ"]),
        "ㄨ": Set(["ㄚ", "ㄛ", "ㄞ", "ㄟ", "ㄢ", "ㄣ", "ㄤ", "ㄥ"]),
        "ㄩ": Set(["ㄝ", "ㄢ", "ㄣ", "ㄥ"])
    ]
    static let allowedCandidatePunctuation = CharacterSet(charactersIn: "，。、！？：；（）「」『』《》〈〉—…．·")

    static func isToneMarkSymbol(_ symbol: String) -> Bool {
        guard symbol.unicodeScalars.count == 1, let scalar = symbol.unicodeScalars.first else { return false }
        return toneMarks.contains(scalar)
    }

    static func prewarmLexicon() {
        traditionalChineseProvider.prewarm()
    }

    static func prewarmRuntime() {
        prewarmLexicon()
        _ = candidateRanker.isModelLoaded
        _ = traditionalChineseProvider.resolveCandidates(for: "ㄧ˙")
        _ = traditionalChineseProvider.resolveComposition(
            tokens: [InputToken(languageID: traditionalChineseProvider.languageID, rawValue: "ㄧ˙")]
        )
        _ = EnglishIMEEngine.exactSurfaceCandidates(for: "up")
        _ = EnglishIMEEngine.canExtendToken("u")
        _ = EnglishIMEEngine.isExactWord("up")
        _ = UnifiedCompositionEngine.mergeSpanCoverages(for: "jup")
    }
}
