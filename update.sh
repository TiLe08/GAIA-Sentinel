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

echo "Downloading https://github.com/${REPO_SLUG}/archive/refs/heads/${BRANCH}.zip ..."
curl -fsSL "https://github.com/${REPO_SLUG}/archive/refs/heads/${BRANCH}.zip" -o "$TMP_DIR/update.zip"
unzip -q "$TMP_DIR/update.zip" -d "$TMP_DIR"
EXTRACTED="$(find "$TMP_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"

for item in "$EXTRACTED"/* "$EXTRACTED"/.*; do
  name="$(basename "$item")"
  case "$name" in
    .|..|data|.env|.gaia-repo|node_modules) continue ;;
  esac
  [ -e "$item" ] || continue
  rm -rf "./$name"
  cp -R "$item" "./$name"
done

echo "Syncing npm packages..."
npm install
echo "[DONE] Update complete. Preserved data/ and .env."
