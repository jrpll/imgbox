#!/usr/bin/env bash
cd "$(dirname "$0")/frontend"
if ! command -v npm >/dev/null 2>&1; then
  curl -LsSf https://deb.nodesource.com/setup_lts.x | bash -
  apt-get install -y nodejs
fi
npm install
npm run build
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  . "$HOME/.local/bin/env"
fi
cd ../server
uv sync
