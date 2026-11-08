# metalsql.praponb.com on the Mac mini

The public site runs on the Mac mini M6 (32 GB). It moved there from the M2 MacBook Air on 2026-11-08. On the M2
the tunnel and the app had been started by hand, so the site went down whenever the M2 slept. Two LaunchDaemons start
at boot (after the FileVault unlock) without a GUI login and run as `praponb`:

| Daemon | What |
| --- | --- |
| `com.praponb.metalsql` | `scripts/serve.sh` → Streamlit `app.py` on **127.0.0.1:8503**, settings from `.env` |
| `com.praponb.cloudflared-metalsql` | Cloudflare Tunnel `metalsql` (`b4d95eeb…`), config `~/.cloudflared/metalsql-config.yml` |

Ports on this Mac: 8501 = Finetuning-LLM `make app`, 8502 = sql2pyspark.praponb.com, 8503 = MetalSQL.

**Login**: since 2026-11-08 the site is behind **Cloudflare Access** (Zero Trust team `praponb`, application
`metalsql`, policy *Owner only*: sign in with Cloudflare or an emailed one-time code). The app's own password
(`METALSQL_APP_PASSWORD`) stays on as a second layer. Check: an anonymous `curl -sI https://metalsql.praponb.com/` must
return `302` to `praponb.cloudflareaccess.com`.

Settings (`.env`, git-ignored): `METALSQL_MODEL_ID=mlx-community/Qwen3-4B-Instruct-2507-4bit`,
`METALSQL_MLX_MEMORY_LIMIT_GB=6`, `METALSQL_DUCKDB_MEMORY_LIMIT=3GB`, `METALSQL_APP_PASSWORD` (required by
`install.sh`), `HF_HUB_OFFLINE=1`. The Mac also trains models and serves sql2pyspark, so the small model
and caps stay; Qwen3-30B-A3B (17.5 GB) would compete with training for memory.

## Install

```bash
cd ~/GitHub/metalsql && uv sync                 # .venv (Python 3.12)
sudo zsh deploy/macmini/install.sh              # copies the plists to /Library/LaunchDaemons and loads them
```

## Operate

```bash
sudo launchctl print system/com.praponb.metalsql | grep -E 'state|pid'
sudo launchctl kickstart -k system/com.praponb.metalsql        # restart after a code or .env change
tail -f ~/Library/Logs/metalsql/{app,cloudflared}.log
cloudflared --config /dev/null tunnel info metalsql            # connectors (without --config /dev/null the
                                                               # default ~/.cloudflared/config.yml tunnel is shown)
```

## Uninstall

```bash
for L in com.praponb.metalsql com.praponb.cloudflared-metalsql; do
  sudo launchctl bootout system/$L; sudo rm /Library/LaunchDaemons/$L.plist; done
```
