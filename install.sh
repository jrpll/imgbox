#!/usr/bin/env bash
cd "$(dirname "$0")/frontend"
if ! command -v npm >/dev/null 2>&1; then
  curl -LsSf https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
  . "$HOME/.nvm/nvm.sh"
  nvm install --lts
fi
npm install
npm run build
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  . "$HOME/.local/bin/env"
fi
cd ../server
uv sync
