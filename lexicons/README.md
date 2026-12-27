# 開放詞庫匯入

這個目錄記錄由教育部／萌典與 Wikidata 匯入的詞條來源。可載入資料位於既有的 `phrase_map.tsv` 與 `english_words.tsv`，因此一般 app 建置會一併打包，不需要另外連線查詞。

## 本次匯入

2026-09-08 匯入新增 **85,922 筆中文詞目／讀音配對**、**10,669 筆英文名稱／別名對應**。數量以查詢鍵與顯示文字配對計算，同一詞的不同讀音或別名可能各占一筆，不等同獨立詞目數。

一般建置會把本文件附於 app 的 `Contents/Resources/Lexicon-Licenses.md`，隨詞庫提供來源及授權標示。

## 資料與用途

- `imported_entries.jsonl`：逐詞記錄語言、查詢鍵、顯示文字、輸出行及來源。教育部詞條另外保留原始注音；Wikidata 詞條記錄 Q 編號。
- `import_manifest.json`：來源版本、下載檔案 SHA-256、分類、權重及匯入數量。
- 原始下載快照位於本機 `data/lexicon-import/`，不隨程式發布。這些資料用於詞庫轉換，不是 NN 訓練資料。

## 匯入規則

中文僅接受 2–8 字、字形完整，且具有逐音節完整詞讀音的詞條。注音空格移除，輕聲記號依引擎格式置於音節末尾，原始字形與讀音另存來源紀錄。不用單字讀音拼接猜測人名或品牌讀音。

英文以 Wikidata 的程式語言、軟體、作業系統、品牌、公司、上市公司、製造商及電子遊戲分類為來源。各分類取具有至少 5 個 Wikimedia 站點連結的條目，依站點連結數排序，最多 2,000 個項目；這是知名度篩選，不是實際輸入詞頻。保留英文名稱原有大小寫，以連續小寫鍵序查詢；英文別名及縮寫使用較低權重，候選顯示對應的正式名稱。目前英文引擎不接受數字等鍵序，這類名稱先不匯入，不擅自刪掉名稱中的數字或符號。

中文詞條與既有 common／phrase 字庫共同去重，英文以查詢鍵與顯示文字去重。既有詞條及權重不改寫；新增中文權重為 0，新增英文正式名稱權重為 200、別名為 150。這些權重只表示補充候選，並非語料統計頻率。

重編辭典含歷史詞彙，Wikidata 也可能收錄舊產品或歧義名稱。來源資料用來擴充覆蓋範圍，不保證所有輸入情境的首選都符合意圖。

## 重現匯入

在專案根目錄執行：

```sh
python3 scripts/import_lexicons.py --fetch
python3 scripts/import_lexicons.py --apply
```

第一個指令下載缺少的來源快照並預覽匯入數量，已有快照不覆寫；第二個指令寫入字庫與來源清單。重新執行會先辨識本工具前次輸出，不重複累加。前次匯入行若已被人工改動，工具會停止，避免覆蓋修改。

寫入前會建立 `.import.bak` 備份。確認本次字庫、來源清單與格式無誤後，再移除本次備份。更新上游資料時，應另存目前來源快照與 manifest，再下載新快照；完整資料版本以 manifest 的修訂號與雜湊為準。

## 授權與標示

### 教育部重編國語辭典修訂本

- 原著者：教育部國語推行委員會；辭典文字資料著作權為中華民國教育部所有。
- 企劃執行：國家教育研究院。
- 原始資料：[教育部國語辭典公眾授權網](https://language.moe.gov.tw/001/Upload/Files/site_content/M0001/respub/index.html)。
- 機器可讀來源：[g0v/moedict-data](https://github.com/g0v/moedict-data)，實際修訂號記錄於 manifest。
- 辭典資料依 [CC BY-ND 3.0 Taiwan](https://creativecommons.org/licenses/by-nd/3.0/tw/) 提供；萌典資料倉庫說明，格式轉換與後續應用不受禁止改作文字內容的條件限制。其格式轉換、重新編排的編輯著作權（如有）由 kcwu 以 CC0 釋出。
- 本工具擷取詞目與完整注音並轉換儲存格式，不改寫釋義或造出原典沒有的詞目／讀音配對。`original_bopomofo` 保留原始讀音標記。匯入檔的資料授權不因轉換而改成程式碼授權。

### Wikidata

Wikidata 的主命名空間結構化資料依 [CC0](https://www.wikidata.org/wiki/Wikidata:Licensing) 提供。每個匯入名稱可依 Q 編號回查 `https://www.wikidata.org/wiki/Q…`；來源查詢與下載檔雜湊保留於 manifest 與本機快照。名稱收錄不代表原廠背書。

## 繁中上下文統計

`src/unifyIME/Resources/context_usage.tsv` 提供既有候選的主要詞性、相鄰詞性分布、單字獨立使用率、詞形出現次數、詞性搭配與多字詞結合度。建表時合併下列來源，輸出彙總統計。輸入法離線讀取此檔。完整讀音與可選詞仍由原有字詞庫提供。

- Universal Dependencies 的 Chinese GSD 維護團隊提供繁體中文詞性與斷詞。本表使用 r2.16 的訓練集，來源檔 SHA-256 為 `4d1c91109b90deb44037387b67337683f3dd8372dd6e2e09a63eaceccfea6a7e`。[UD Chinese GSD r2.16](https://github.com/UniversalDependencies/UD_Chinese-GSD/tree/r2.16)
- Hermit Dave 的 FrequencyWords 繁中前五萬詞頻表取自 OPUS OpenSubtitles 2018，用來估計日常詞形與字的出現比例。版本為 `f8a65e6ddc17e0baa2e366a909986798d8dbe55b`，檔案 SHA-256 為 `b3bfa426ebd05225b1963cd557ce844d52912c5534c08b40ebeaec8768f36034`。[FrequencyWords 繁中資料與授權](https://github.com/hermitdave/FrequencyWords/tree/f8a65e6ddc17e0baa2e366a909986798d8dbe55b)
- 教育部重編國語辭典使用本目錄 manifest 中的萌典快照。依釋義及例句的斷詞結果統計觀測次數與前後文，原文與例句未收錄於統計表。著作者與授權詳見上方教育部標示。

GSD 與 FrequencyWords 詞頻資料採 CC BY-SA 4.0。本專案將兩者轉換成統計欄位並與辭典觀測彙整，產生的統計表依相同授權提供。[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

### 台灣常用字詞與字幕編碼

字幕詞頻表含有部分以 GBK 誤讀的 Big5 文字。建表時會先核對教育部釋義、例句和 GSD 訓練集。只有當原詞的每個字都未在這些文本中出現、位元組可來回轉換，而且還原後的詞至少出現三次，才略過這筆字幕觀測。可疑次數不轉給其他字，也不會因此刪除原有字詞。

對於字幕未收錄的詞，建表程式會另外統計教育部例句。至少出現三次、在現有字庫中只有一組讀音，並有辭典詞目或 GSD 斷詞支持的字詞，才會補充候選窗的排序依據。GSD 曾標為專名的詞不補分。多字詞還須在例句中呈現正結合度。以例句觀測次數 `n` 計算權重，將結合度乘上 `n / (n + 8)`，避免少數例句推高生僻詞。候選窗的例句次數則乘上字幕總詞數與例句總詞數之比的平方根。

建表程式預設讀取 `src/unifyIME/Resources` 下的 `common_map.tsv`、`phrase_map.tsv`。多字詞的結合度與候選窗統計只保留字庫可用的詞形。更新字庫後請一併重建統計表。新版表補上 504 個單字與 3,897 個多字詞的例句證據，並排除 986 個單字的可疑字幕詞頻。原始字庫、讀音權重及個人選字紀錄均保留。

在 macOS 準備上述版本的 `zh_gsd-ud-train.conllu`、`zh_tw_50k.txt` 與既有的萌典快照後，可在專案根目錄重建。斷詞使用系統 ICU 的繁中詞界規則，跨系統版本可能出現差異。

```sh
python3 scripts/build_context_stats.py \
  --treebank zh_gsd-ud-train.conllu \
  --subtitles zh_tw_50k.txt \
  --moedict data/lexicon-import/moedict.json.xz \
  --output src/unifyIME/Resources/context_usage.tsv
python3 src/unifyIME/scripts/context_usage_smoke.py
```

### 相鄰字統計

`src/unifyIME/Resources/usage_pairs.bin` 取自 [agentlans/traditional-chinese](https://huggingface.co/datasets/agentlans/traditional-chinese)，沿用 [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)。原始分片資訊見本機模型的 `phonetic-training.json`。這份衍生資料只含常見相鄰漢字的對數分數，以及從正式讀音詞庫整理的多音字索引。它不會新增詞條或改寫選字紀錄。

下載並安裝同版模型後，可用下列指令重建。一般建置使用已附的統計檔，未安裝模型也可使用。

```sh
python3 scripts/build_usage_pairs.py \
  "$HOME/Library/Application Support/UnifyIME/CommitModel/76658a7653618590e589c8865a9d29fba6adb8a9f3c954e0e6599f8e50d002b3/context_counts.bin" \
  src/unifyIME/Resources/usage_pairs.bin
```

### 長句字元條件機率

全一輸入法的 `usage_ngrams.bin` 與 `usage_pairs.bin` 包含由 **agentlans** 發布的 [traditional-chinese 繁體中文資料庫](https://huggingface.co/datasets/agentlans/traditional-chinese) 衍生的統計。原資料庫和這兩份衍生統計採用 [Open Data Commons Attribution License 1.0（ODC-By 1.0）](https://opendatacommons.org/licenses/by/1-0/)。建置時會將本說明一併放入 `Contents/Resources/Lexicon-Licenses.md`，未安裝本機 AI 的使用者也可查閱。

來源分片依 `phonetic-training.json` 核對。各分片均含 10,000 篇文件。

| 分片 | SHA-256 |
| --- | --- |
| `tw-1.jsonl.zst` | `d2c417ca415dc57f1af2ea7bb0fd0ea0971b9473f5693ed1d4e5312966fcde97` |
| `tw-8.jsonl.zst` | `cef87eb016258ae80670aee09d005cbf2c780a856055ce507e08485ba586ed84` |
| `tw-16.jsonl.zst` | `ff914a81d9a07c8a8c47231273153519975626b0c135fc90491cce691a8421e3` |
| `tw-24.jsonl.zst` | `55e2df78ea649cb80741d5d1bce3101912f1ab1a3a625a14b81a4a5ead1713b1` |

重建長句統計表只讀取指定版本的 `context_counts.bin`，不讀取輸入測試的文章或按鍵。程式會核對來源 SHA-256 為 `dd43d7d5c6bd5696fad2a44c7abe202ef61008133199af61a3e15345c3f209d5`。重建後 `usage_ngrams.bin` 的 SHA-256 為 `19dd1c3b6193882355de2fed6cbe0cd5459ce56dae935995da8d1969c1506e8a`。

建表時將一至四字的觀測數轉成條件機率。各長度的最低觀察次數依序為 1、2、4、8。若前文出現 `n` 次，採用 `8 + 1.8 × √n` 作為較短前文的先驗權重。機率以十倍負自然對數四捨五入後存成一個位元組。索引每 64 筆用一組位元記錄是否有更長的前文。統計表保留 2,469,433 筆二至四字觀測及句界組合，檔案大小為 10,310,351 位元組。輸入法可直接映射檔案查詢，毋須展開完整計數表或啟動外部執行環境。

```sh
python3 scripts/build_usage_ngrams.py \
  "$HOME/Library/Application Support/UnifyIME/CommitModel/76658a7653618590e589c8865a9d29fba6adb8a9f3c954e0e6599f8e50d002b3/context_counts.bin" \
  src/unifyIME/Resources/usage_ngrams.bin
python3 src/unifyIME/scripts/context_usage_smoke.py
```

## 混打用英文詞頻

混打引擎使用 wordfreq 3.0.2 的英文詞頻，估計連續字母組成英文詞的可能性。此統計表隨程式離線提供。除了常用詞，也收錄由已收錄的詞連成的較少見詞和名稱，例如 otterbox 和 imovie，避免打字時被拆成幾個詞；詞庫裡分開寫的詞組不收。重建使用上游語料，輸入測試的例句與答案均不參與建表。[wordfreq 3.0.2](https://doi.org/10.5281/zenodo.7199437)

原始統計由 Robyn Speer 等人彙整多種語料，資料採 CC BY-SA 4.0。衍生資源 `mixed_english_usage.json` 保留來源標示並使用相同授權。各語料的貢獻者與授權詳見上游清單。[wordfreq 資料來源與授權](https://github.com/rspeer/wordfreq/blob/v3.0.2/README.md#license) [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

下載指定版本的英文資料檔，核對 SHA-256 為 `dffae8066b78dce0a6667cf5f58e567054f902674667090a7ac8a8a44628b05c`，先建好下節的 `mixed_english_context.tsv`，再於專案根目錄重建。[固定版本英文詞頻檔](https://raw.githubusercontent.com/rspeer/wordfreq/372f6dbb3bd2ad4b675a3b18b94d44d0dd5fea8b/wordfreq/data/large_en.msgpack.gz)

```sh
python3 src/englishIME/scripts/build_mixed_english_usage.py large_en.msgpack.gz src/englishIME/Resources/mixed_english_usage.json
```

一般英文的詞頻低估了中文文章常用的 AI、GPU 等縮寫。`mixed_english_context.tsv` 另外記錄繁體中文文章裡夾用的英文詞，以及各詞出現在幾篇文章。資料取自 [agentlans/traditional-chinese](https://huggingface.co/datasets/agentlans/traditional-chinese) 的第 8、24 分片，沿用 [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)，分片雜湊值見[長句字元條件機率](#長句字元條件機率)。至少出現在三篇文章的詞才收錄。中間有大寫的詞本來就是連寫的名稱，例如 AirPods，只要一篇就收錄，文章數最多記為 2；這些列只用來認得名稱，不計入總數。網址、檔名與產品編號中的片段不計，分開寫比合寫常見的詞也不收合寫。

```sh
python3 src/englishIME/scripts/build_mixed_english_context.py \
  src/englishIME/Resources/mixed_english_context.tsv tw-8.jsonl.zst tw-24.jsonl.zst
```
