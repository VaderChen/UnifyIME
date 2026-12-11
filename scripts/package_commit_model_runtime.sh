#!/bin/zsh
# 製作獨立於小型 DMG 的 arm64 模型執行環境。
set -euo pipefail

if [[ "$#" != 2 || ! -x "$1/bin/python3.12" || "${2:t}" != "UnifyIME-CommitModel-Runtime-arm64.zip" ]]; then
  print -u2 "用法：$0 <執行環境目錄> <UnifyIME-CommitModel-Runtime-arm64.zip>"
  exit 2
fi
runtime="${1:A}"
archive="${2:A}"
[[ ! -e "$archive" ]]
identity="${UNIFYIME_SIGN_IDENTITY:-}"
profile="${UNIFYIME_NOTARY_PROFILE:-VaderApp}"
if [[ "$identity" != "Developer ID Application:"* ]]; then
  print -u2 '請以 UNIFYIME_SIGN_IDENTITY 提供 Developer ID Application。'
  exit 2
fi
mkdir -p "${archive:h}"
stage="$(mktemp -d "${archive:h}/.commit-model-runtime.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
app="$stage/UnifyIMECommitModelRuntime.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
ditto "$runtime" "$app/Contents/Resources/runtime"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.vader.UnifyIME.CommitModelRuntime</string>
<key>CFBundleName</key><string>全一輸入法本機模型執行環境</string>
<key>CFBundleExecutable</key><string>RuntimeInfo</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>LSMinimumSystemVersion</key><string>15.0</string>
<key>LSBackgroundOnly</key><true/>
</dict></plist>
PLIST
printf '%s\n' 'print("全一輸入法會自動載入這個本機模型執行環境。")' > "$stage/RuntimeInfo.swift"
swiftc -O -target arm64-apple-macos15.0 "$stage/RuntimeInfo.swift" -o "$app/Contents/MacOS/RuntimeInfo"
while IFS= read -r -d '' file; do
  codesign --force --options runtime --timestamp --sign "$identity" "$file"
done < <(find "$app/Contents/Resources/runtime" -type f \( -name '*.so' -o -name '*.dylib' -o -name python3.12 \) -print0)
codesign --force --options runtime --timestamp --sign "$identity" "$app"
codesign --verify --deep --strict "$app"
ditto -c -k --sequesterRsrc --keepParent "$app" "$stage/submission.zip"
xcrun notarytool submit "$stage/submission.zip" --keychain-profile "$profile" --wait
xcrun stapler staple "$app"
xcrun stapler validate "$app"
/usr/sbin/spctl --assess --type execute "$app"
ditto -c -k --sequesterRsrc --keepParent "$app" "$stage/release.zip"
mv "$stage/release.zip" "$archive"
shasum -a 256 "$archive"
