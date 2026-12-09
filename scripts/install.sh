#!/usr/bin/env sh
# agent0 installer: puts a self-updating `agent0` command on PATH.
#
# Downloads the latest successful CI Linux binary (or a GitHub Release if
# present), installs it under ~/.agent0/bin/agent0.real, and drops a tiny
# launcher at ~/.local/bin/agent0. The launcher refreshes the real binary
# at most once per 6h (background, best-effort) so `agent0` anywhere always
# runs a current build. Re-run this script any time to force an update.
set -eu

REPO="${AGENT0_REPO:-exec-architect0/agent0}"
INSTALL_DIR="${HOME}/.agent0/bin"
LAUNCHER_DIR="${HOME}/.local/bin"
REAL="${INSTALL_DIR}/agent0.real"
LAUNCHER="${LAUNCHER_DIR}/agent0"
STAMP="${INSTALL_DIR}/.last-update"

command -v curl >/dev/null 2>&1 || { echo "install: curl is required" >&2; exit 1; }
mkdir -p "$INSTALL_DIR" "$LAUNCHER_DIR"

TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

# 1) Prefer a published GitHub Release asset.
URL=""
if [ -z "${AGENT0_FORCE_CI:-}" ]; then
  URL="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null \
    | grep -o '"browser_download_url": *"[^"]*agent0-Linux[^"]*"' \
    | head -n 1 | sed 's/.*"\([^"]*\)"/\1/' || true)"
fi

# 2) Fall back to the latest successful CI artifact on main.
if [ -z "$URL" ]; then
  RUN_ID="$(curl -fsSL "https://api.github.com/repos/${REPO}/actions/runs?branch=main&status=success&per_page=1" \
    | grep -o '"id": [0-9]*' | head -n 1 | awk '{print $2}')"
  [ -n "$RUN_ID" ] || { echo "install: no successful CI run found for ${REPO}" >&2; exit 1; }
  URL="https://nightly.link/${REPO}/actions/runs/${RUN_ID}/agent0-Linux.zip"
  echo "install: using CI run ${RUN_ID} (nightly.link mirror)"
fi

echo "install: downloading ${URL}"
curl -fSL "$URL" -o "$TMP"
if [ "${URL%.zip}" != "$URL" ]; then
  unzip -o -q "$TMP" -d "$INSTALL_DIR/.unzip-tmp"
  mv "$INSTALL_DIR/.unzip-tmp/agent0" "$REAL"
  rm -rf "$INSTALL_DIR/.unzip-tmp"
else
  mv "$TMP" "$REAL"
fi
chmod +x "$REAL"

cat > "$LAUNCHER" <<'LAUNCHER_EOF'
#!/usr/bin/env sh
# agent0 launcher — auto-updates ~/.agent0/bin/agent0.real at most once per 6h.
REAL="$HOME/.agent0/bin/agent0.real"
STAMP="$HOME/.agent0/bin/.last-update"
REPO="${AGENT0_REPO:-exec-architect0/agent0}"
mkdir -p "$HOME/.agent0/bin" 2>/dev/null || true
now=$(date +%s 2>/dev/null || echo 0)
last=0
[ -f "$STAMP" ] && last=$(cat "$STAMP" 2>/dev/null || echo 0)
case "$last" in ''|*[!0-9]*) last=0 ;; esac
if [ "$now" -gt 0 ] && [ $((now - last)) -gt 21600 ]; then
  echo "$now" > "$STAMP" 2>/dev/null || true
  (
    tmp="$(mktemp)" || exit 0
    url=""
    url=$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null | grep -o '"browser_download_url": *"[^"]*agent0-Linux[^"]*"' | head -n 1 | sed 's/.*"\([^"]*\)"/\1/') || url=""
    if [ -z "$url" ]; then
      rid=$(curl -fsSL "https://api.github.com/repos/${REPO}/actions/runs?branch=main&status=success&per_page=1" 2>/dev/null | grep -o '"id": [0-9]*' | head -n 1 | awk '{print $2}') || rid=""
      [ -n "$rid" ] && url="https://nightly.link/${REPO}/actions/runs/${rid}/agent0-Linux.zip"
    fi
    if [ -n "$url" ] && curl -fsSL "$url" -o "$tmp" 2>/dev/null; then
      case "$url" in
        *.zip)
          d="$(mktemp -d)" && unzip -o -q "$tmp" -d "$d" 2>/dev/null && [ -f "$d/agent0" ] && mv "$d/agent0" "$REAL.new" && chmod +x "$REAL.new" && mv "$REAL.new" "$REAL"
          rm -rf "$d" ;;
        *)
          chmod +x "$tmp" && mv "$tmp" "$REAL.new" && mv "$REAL.new" "$REAL" ;;
      esac
    fi
    rm -f "$tmp"
  ) >/dev/null 2>&1 &
fi
exec "$REAL" "$@"
LAUNCHER_EOF
chmod +x "$LAUNCHER"
date +%s > "$STAMP" 2>/dev/null || true

echo "install: agent0 -> $REAL (launcher: $LAUNCHER)"
case ":$PATH:" in
  *":${LAUNCHER_DIR}:"*) ;;
  *) echo "install: NOTE ${LAUNCHER_DIR} is not on PATH; add it to your shell profile." ;;
esac
"$LAUNCHER" --version
