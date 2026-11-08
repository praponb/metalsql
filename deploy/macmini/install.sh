#!/bin/zsh
# Install (or reinstall) the two LaunchDaemons that serve metalsql.praponb.com from the Mac mini.
#   sudo zsh deploy/macmini/install.sh
# Needs: `uv sync` done (./.venv), .env with METALSQL_APP_PASSWORD, ~/.cloudflared/metalsql-config.yml -> :8503.
set -e
[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
cd "$(dirname "$0")"
REPO=/Users/praponb/GitHub/metalsql
LABELS=(com.praponb.metalsql com.praponb.cloudflared-metalsql)

[[ -x $REPO/.venv/bin/streamlit ]] || { echo "missing $REPO/.venv: run 'uv sync' first"; exit 1; }
grep -q '^METALSQL_APP_PASSWORD=.' $REPO/.env || { echo "set METALSQL_APP_PASSWORD in .env first (the site is public)"; exit 1; }
grep -q '127.0.0.1:8503' /Users/praponb/.cloudflared/metalsql-config.yml || { echo "metalsql-config.yml must point at 127.0.0.1:8503"; exit 1; }
sudo -u praponb mkdir -p /Users/praponb/Library/Logs/metalsql

for L in $LABELS; do
  launchctl bootout system/$L 2>/dev/null || true
  install -m 644 -o root -g wheel $L.plist /Library/LaunchDaemons/$L.plist
  plutil -lint /Library/LaunchDaemons/$L.plist >/dev/null
  launchctl bootstrap system /Library/LaunchDaemons/$L.plist
  echo "loaded $L"
done

echo "waiting for the app ..."
for i in {1..90}; do curl -sf http://127.0.0.1:8503/_stcore/health >/dev/null && break; sleep 1; done
echo "app: $(curl -s http://127.0.0.1:8503/_stcore/health)"
for L in $LABELS; do printf '%-36s %s\n' $L "$(launchctl print system/$L | awk '/^\tstate =/{print $3}')"; done
