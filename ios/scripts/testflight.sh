#!/usr/bin/env bash
# Archive the app, sign it, and upload it to TestFlight with an App Store
# Connect API key. Run by CI; needs these environment variables:
#   ASC_KEY_ID, ASC_ISSUER_ID, ASC_KEY_P8 (the .p8 file's text), TEAM_ID,
#   BUNDLE_ID, BUILD_NUMBER.
# The key is written to a private temporary file and deleted at the end.
set -euo pipefail
for v in ASC_KEY_ID ASC_ISSUER_ID ASC_KEY_P8 TEAM_ID BUNDLE_ID BUILD_NUMBER; do
  if [ -z "${!v:-}" ]; then echo "Missing setting: $v" >&2; exit 1; fi
done
work="${RUNNER_TEMP:-$(mktemp -d)}"
key="$work/AuthKey.p8"
umask 077
printf '%s\n' "$ASC_KEY_P8" > "$key"
trap 'rm -f "$key"' EXIT
auth=(-allowProvisioningUpdates -authenticationKeyPath "$key"
      -authenticationKeyID "$ASC_KEY_ID" -authenticationKeyIssuerID "$ASC_ISSUER_ID")

xcodebuild archive -project ios/App/SilentSpeak.xcodeproj -scheme SilentSpeak \
  -configuration Release -destination generic/platform=iOS \
  -archivePath "$work/SilentSpeak.xcarchive" \
  CURRENT_PROJECT_VERSION="$BUILD_NUMBER" "${auth[@]}"

cat > "$work/export.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>app-store-connect</string>
  <key>destination</key><string>upload</string>
  <key>teamID</key><string>$TEAM_ID</string>
  <key>signingStyle</key><string>automatic</string>
  <key>manageAppVersionAndBuildNumber</key><false/>
</dict></plist>
PLIST

xcodebuild -exportArchive -archivePath "$work/SilentSpeak.xcarchive" \
  -exportOptionsPlist "$work/export.plist" -exportPath "$work/export" "${auth[@]}"
echo "Uploaded build $BUILD_NUMBER. It shows in TestFlight after Apple finishes processing it."
