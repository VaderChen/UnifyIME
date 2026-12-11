#!/bin/zsh
# 檢查版控中的大型檔案：超過門檻且不在允許清單時失敗，避免誤提交模型或資料集。
# 用法：scripts/check_large_files.sh [門檻MB，預設 25]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIMIT_MB="${1:-25}"
LIMIT_BYTES=$(( LIMIT_MB * 1024 * 1024 ))

# 已知且刻意保存的大型資料；新增項目前先評估是否改用 Release 附檔或 Git LFS。
ALLOWED=(
  "lexicons/imported_entries.jsonl"
  "src/unifyIME/Resources/phrase_map.tsv"
  "src/unifyIME/Resources/common_map.tsv"
  "src/englishIME/Resources/english_words.tsv"
)
ALLOWED_LIMIT_BYTES=$(( 50 * 1024 * 1024 ))  # GitHub 單檔 50 MB 起警告

cd "$ROOT"
failed=0
# 已追蹤檔與暫存區新增檔都檢查。
{ git ls-files -z; git diff --cached --name-only --diff-filter=AM -z; } | sort -zu | while IFS= read -r -d '' file; do
  [[ -f "$file" ]] || continue
  size=$(stat -f %z "$file")
  if (( ${ALLOWED[(Ie)$file]} )); then
    if (( size > ALLOWED_LIMIT_BYTES )); then
      echo "FAIL 允許清單檔案超過 50 MB：$file ($size bytes)"
      failed=1
    fi
  elif (( size > LIMIT_BYTES )); then
    echo "FAIL 超過 ${LIMIT_MB} MB：$file ($size bytes)"
    failed=1
  fi
done
# while 在子 shell 以外執行（zsh），failed 可直接讀取。
if (( failed )); then
  exit 1
fi
echo "OK 無超過 ${LIMIT_MB} MB 的未核准檔案"
