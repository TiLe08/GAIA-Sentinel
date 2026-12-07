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
REPO_SLUG=""

if [ -f "$REPO_FILE" ]; then
  REPO_SLUG="$(tr -d '[:space:]' < "$REPO_FILE")"
fi

if [ -z "$REPO_SLUG" ]; then
  read -r -p "Enter GitHub repository (owner/repo): " REPO_INPUT
  REPO_SLUG="${REPO_INPUT#https://github.com/}"
  REPO_SLUG="${REPO_SLUG#http://github.com/}"
  REPO_SLUG="${REPO_SLUG%.git}"
  REPO_SLUG="${REPO_SLUG%/}"
  if [ -z "$REPO_SLUG" ]; then
    echo "[ERROR] Repository slug required."
    exit 1
  fi
  printf '%s\n' "$REPO_SLUG" > "$REPO_FILE"
fi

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
