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
trap 'rm -f "$key"' EXIT
# The key's text often loses its line breaks when pasted (on a phone, or
# through a form). Rebuild a standard PEM file from whatever arrived: the
# base64 body between the BEGIN and END lines, or the bare body, in lines of
# 64 characters. Nothing about the key is printed.
ASC_KEY_P8="$ASC_KEY_P8" python3 - "$key" <<'PY'
import base64, os, re, sys
raw = os.environ["ASC_KEY_P8"].replace("\\n", "\n").replace("\r", "")
body = re.sub(r"-----(BEGIN|END)[A-Z ]*-----", "", raw)
body = re.sub(r"\s+", "", body)
try:
    der = base64.b64decode(body, validate=True)
except Exception:
    sys.exit("ASC_KEY_P8 is not a .p8 key: paste the whole file, BEGIN and END lines included.")
if len(der) < 100:
    sys.exit("ASC_KEY_P8 looks cut short: paste the whole .p8 file.")
lines = [body[i:i + 64] for i in range(0, len(body), 64)]
with open(sys.argv[1], "w") as f:
    f.write("-----BEGIN PRIVATE KEY-----\n" + "\n".join(lines) + "\n-----END PRIVATE KEY-----\n")
PY
if ! openssl pkey -in "$key" -noout 2>/dev/null; then
  echo "ASC_KEY_P8 is not a valid private key: paste the whole .p8 file again." >&2
  exit 1
fi
auth=(-allowProvisioningUpdates -authenticationKeyPath "$key"
      -authenticationKeyID "$ASC_KEY_ID" -authenticationKeyIssuerID "$ASC_ISSUER_ID")

# The archive is not signed: signing it would make Xcode create a new
# development certificate on every fresh build machine (its private key stays
# there), and Apple allows only a few, after which builds stop. The export
# below signs the app with Apple's cloud-managed distribution certificate,
# which needs no certificate on this machine.
xcodebuild archive -project ios/App/SilentSpeak.xcodeproj -scheme SilentSpeak \
  -configuration Release -destination generic/platform=iOS \
  -archivePath "$work/SilentSpeak.xcarchive" \
  CURRENT_PROJECT_VERSION="$BUILD_NUMBER" CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO

# What the app and its keyboard are allowed is read by the export from the
# archive's signatures, so each gets one that is nobody's ("-") with that in it:
# a Keychain group for the two alone (LinkStore.swift). The app's own group
# stays first: it is where new items go, and the key of the recordings
# (Vault.swift) is not the keyboard's to read.
app="$work/SilentSpeak.xcarchive/Products/Applications/SilentSpeak.app"
link="$TEAM_ID.$BUNDLE_ID.link"
sign() {                                                      # sign PATH BUNDLE_ID
  local ent="$work/entitlements.plist"
  rm -f "$ent"
  /usr/libexec/PlistBuddy -c "Add :application-identifier string $TEAM_ID.$2" \
    -c "Add :com.apple.developer.team-identifier string $TEAM_ID" \
    -c "Add :keychain-access-groups array" \
    -c "Add :keychain-access-groups:0 string $TEAM_ID.$2" \
    -c "Add :keychain-access-groups:1 string $link" "$ent" > /dev/null
  codesign --force --sign - --entitlements "$ent" --generate-entitlement-der "$1"
}
sign "$app/PlugIns/SilentSpeakKeyboard.appex" "$BUNDLE_ID.keyboard"
sign "$app" "$BUNDLE_ID"

cat > "$work/options.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>app-store-connect</string>
  <key>destination</key><string>DESTINATION</string>
  <key>teamID</key><string>$TEAM_ID</string>
  <key>signingStyle</key><string>automatic</string>
  <key>manageAppVersionAndBuildNumber</key><false/>
</dict></plist>
PLIST

export_to() {                                                 # export_to export|upload
  sed "s/DESTINATION/$1/" "$work/options.plist" > "$work/$1.plist"
  xcodebuild -exportArchive -archivePath "$work/SilentSpeak.xcarchive" \
    -exportOptionsPlist "$work/$1.plist" -exportPath "$work/$1" "${auth[@]}"
}

# First to a file, to see that both really came out signed for the group: a
# keyboard that cannot reach the app is not worth sending.
export_to export
rm -rf "$work/signed"
unzip -q "$work"/export/*.ipa -d "$work/signed"
signed="$work/signed/Payload/SilentSpeak.app"
for bundle in "$signed" "$signed/PlugIns/SilentSpeakKeyboard.appex"; do
  if ! codesign -d --entitlements - --xml "$bundle" 2>/dev/null | grep -F "<string>$link</string>" > /dev/null; then
    echo "::error::$(basename "$bundle") was not signed for the keyboard's link; nothing was uploaded." >&2
    exit 1
  fi
done

export_to upload
echo "Uploaded build $BUILD_NUMBER. It shows in TestFlight after Apple finishes processing it."
