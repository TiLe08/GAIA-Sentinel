#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  Gaia Sentinel — Local Update Utility (macOS / Linux)"
echo "============================================================"
echo "Preserves: ./data/ (SQLite checkpoints & discoveries) and ./.env"
echo

if [ -d ".git" ]; then
  echo "[Mode: Git Repository Detected]"
  git pull --ff-only
  npm install
  echo "[DONE] Updated via git pull."
  exit 0
fi

REPO_FILE=".gaia-repo"
BRANCH="main"
REPO_SLUG="TiLe08/GAIA-Sentinel"

if [ -f "$REPO_FILE" ]; then
  SAVED_SLUG="$(tr -d '[:space:]' < "$REPO_FILE")"
  if [ -n "$SAVED_SLUG" ]; then
    REPO_SLUG="${SAVED_SLUG#https://github.com/}"
    REPO_SLUG="${REPO_SLUG#http://github.com/}"
    REPO_SLUG="${REPO_SLUG%.git}"
    REPO_SLUG="${REPO_SLUG%/}"
  fi
fi

echo "Repository: https://github.com/${REPO_SLUG} (branch: ${BRANCH})"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

TOKEN="${GITHUB_TOKEN:-}"
if [ -z "$TOKEN" ] && [ -f ".gaia-token" ]; then
  TOKEN="$(tr -d '[:space:]' < ".gaia-token")"
fi
if [ -z "$TOKEN" ] && command -v gh >/dev/null 2>&1; then
  TOKEN="$(gh auth token 2>/dev/null || true)"
fi

if [ -n "$TOKEN" ]; then
  echo "Downloading (authenticated) https://api.github.com/repos/${REPO_SLUG}/zipball/${BRANCH} ..."
  curl -fsSL \
    -H "Authorization: Bearer ${TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/${REPO_SLUG}/zipball/${BRANCH}" \
    -o "$TMP_DIR/update.zip"
else
  echo "Downloading https://github.com/${REPO_SLUG}/archive/refs/heads/${BRANCH}.zip ..."
  curl -fsSL "https://github.com/${REPO_SLUG}/archive/refs/heads/${BRANCH}.zip" -o "$TMP_DIR/update.zip"
fi

unzip -q "$TMP_DIR/update.zip" -d "$TMP_DIR"
EXTRACTED="$(find "$TMP_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"

for item in "$EXTRACTED"/* "$EXTRACTED"/.*; do
  name="$(basename "$item")"
  case "$name" in
    .|..|data|.env|.gaia-repo|.gaia-token|node_modules) continue ;;
  esac
  [ -e "$item" ] || continue
  rm -rf "./$name"
  cp -R "$item" "./$name"
done

echo "Syncing npm packages..."
npm install
echo "[DONE] Update complete. Preserved data/ and .env."
