#!/bin/bash
# On a GitHub Mac: the newest released Xcode 27, with the Metal toolchain.
set -eu
# Betas cannot upload to App Store Connect, so they are left out.
xcode="$(ls -d /Applications/Xcode_27*.app | grep -viE 'beta|_RC' | sort -V | tail -1)"
test -n "$xcode" || { echo "No released Xcode 27 on this runner"; ls -d /Applications/Xcode_*.app; exit 1; }
sudo xcode-select -s "$xcode"
xcodebuild -version
# Apple's download server sometimes fails for a moment; the build
# cannot compile MLX's Metal kernels without the toolchain, so try
# again rather than going on without it.
have_metal() {
  printf 'kernel void k() {}\n' > "$RUNNER_TEMP/t.metal" &&
    xcrun metal -c "$RUNNER_TEMP/t.metal" -o "$RUNNER_TEMP/t.air" 2>/dev/null
}
for i in 1 2 3 4 5; do
  if have_metal; then echo "Metal toolchain ready"; break; fi
  xcodebuild -downloadComponent MetalToolchain || true
  if have_metal; then echo "Metal toolchain ready"; break; fi
  if [ "$i" = 5 ]; then echo "::error::Could not get the Metal toolchain from Apple"; exit 1; fi
  sleep $((i * 20))
done
