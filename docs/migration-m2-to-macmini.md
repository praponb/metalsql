# MetalSQL: moving from the M2 MacBook Air to the Mac mini M6

Written 2026-11-30. All times are Bangkok time. Run every command **on the Mac mini** unless a step says
otherwise. This guide is `docs/migration-m2-to-macmini.md` in the repo (PR #4).

## Where things stand

| Item | Status |
| --- | --- |
| Live site https://metalsql.praponb.com | ✅ On the mini since 2026-11-08 (LaunchDaemons, port 8503, Cloudflare Access) |
| Repo on GitHub | ✅ PR #3 merged (adds `eval/`); merge PR #4 (this guide) before step 2 |
| Repo checkout on the mini `~/GitHub/metalsql` | ⚠️ Still on 14209c4; needs a pull (step 2) |
| Data `data/sample`, `data/test` | ✅ Identical on both Macs (checksums match) |
| `.env` | ✅ The mini has its own (model, memory limits, app password, `HF_HUB_OFFLINE`) |
| Claude Code memory for this project | ✅ Copied to `~/.claude/projects/-Users-praponb-GitHub-metalsql/memory/` |
| Fine-tune bundle `~/metalsql_ft_bundle` | ✅ Copied and tested with a dry run; ❌ not started (step 4) |
| M2 copy | ❌ To delete (step 5), after steps 1–2 |

---

## 1. Check the live site (2 minutes)

```bash
sudo launchctl print system/com.praponb.metalsql | grep -E 'state|pid'
sudo launchctl print system/com.praponb.cloudflared-metalsql | grep -E 'state|pid'
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8503/_stcore/health   # expect 200
curl -sI https://metalsql.praponb.com/ | head -3                                # expect 302 to praponb.cloudflareaccess.com
```

All four should look right before you change anything. Logs are in `~/Library/Logs/metalsql/{app,cloudflared}.log`.

## 2. Update the repo checkout

`~/GitHub/metalsql` is the **live** checkout: the running site is served from it. This pull only adds
`eval/` and a few `.gitignore` lines, with no app code, so the site does not need a restart.

```bash
cd ~/GitHub/metalsql
git status --short --branch          # expect: ## b_pbv_main...origin/b_pbv_main, no changes
git fetch origin
git merge --ff-only origin/main      # 14209c4 -> latest main (PR #3 eval/, PR #4 this guide)
git push origin b_pbv_main           # moves origin/b_pbv_main to the same commit
git branch -f main origin/main       # optional: the local 'main' branch is stale (7de6abe)
.venv/bin/python -m pytest -q        # expect: 55 passed
```

## 3. Working on the mini from now on

- **Claude Code:** `cd ~/GitHub/metalsql && claude`. The memory notes are already there: deployment,
  cloudflared trap, git workflow, Qwen3-4B quirks and the pending fine-tune.
- **Git:** work on `b_pbv_main`, open a PR to `main`, and merge it yourself, the same as before.
  Never commit `.env` or `data/`.
- **Changes go live on restart.** The live site runs from this checkout, so any code change goes live
  the next time the service restarts:
  ```bash
  sudo launchctl kickstart -k system/com.praponb.metalsql
  ```
- **Try changes on a dev instance first.** Use port 8504; 8501 and 8502 are used by other apps
  and 8503 is the live MetalSQL. It loads its own copy of the model, about 3 GB more memory.
  ```bash
  cd ~/GitHub/metalsql && METALSQL_PORT=8504 zsh scripts/serve.sh   # http://127.0.0.1:8504, Ctrl-C to stop
  ```
- **Cloudflare:** always pass `--config ~/.cloudflared/metalsql-config.yml`. The default config belongs to a
  different tunnel.

## 4. Run the Qwen3.8-9B fine-tune (about 2 hours)

What it does: downloads `keXjos/Qwen3.8-9B-mlx-4Bit` (about 5 GB) and finds how many LoRA layers fit
(8, 4, 2 or 1). Then it trains 3 epochs × 458 steps and tests epoch 0 (no training) and epochs 1–3 on
the 43 questions. Details are in `eval/README.md`.

**4a. Wait until the mini is free.** On 2026-11-30 another project's training job was
using about 10 GB. With it running, fewer layers fit.

```bash
ps -Ao pid,etime,rss,command | grep '[m]lx_lm'   # other training jobs (nothing listed = free)
memory_pressure | tail -1                         # more free memory = more layers
```

**4b. Start it.** It keeps running after you close SSH.

```bash
cd ~/metalsql_ft_bundle
nohup caffeinate -i zsh run_ft.sh > run.log 2>&1 &
tail -f run.log            # Ctrl-C stops watching, not the run
```

The first lines show how many layers fit, for example `training LoRA on the last 4 layers`. Training
progress is printed every 50 steps.

**4c. When `run.log` ends with `done`,** the results are in `~/metalsql_ft_bundle/results/`:
`grade.txt`, `train.log`, `epoch0-3.json` and `probe_*.log`. Ask Claude Code (in `~/GitHub/metalsql`):

> Read ~/metalsql_ft_bundle/results/grade.txt, train.log and the epoch*.json files, and compare the
> fine-tuned epochs with epoch 0 and with Qwen3-4B (39/43).

To keep the results in git, copy `results/*.json` and `grade.txt` into `eval/results_macmini/`, then
commit them on `b_pbv_main` and open a PR.

**If something goes wrong:**

| Symptom | What to do |
| --- | --- |
| `no layer count fits` | Another job is using the memory. Wait, then start again (step 4b). |
| A test takes much longer than about 6 minutes | An epoch's adapter may be broken (repeating `!`). Generated SQL is capped at 512 tokens, so it will finish; just slower. |
| Training stops with `Insufficient Memory` | Something started during training. Rerun with fewer layers: `LAYER_CANDIDATES="2 1" nohup caffeinate -i zsh run_ft.sh > run.log 2>&1 &` |
| Want a 5-minute pipeline check first | `LAYER_CANDIDATES="1" EPOCH_ITERS=3 VAL_BATCHES=2 METALSQL_EVAL_LIMIT=2 zsh run_ft.sh` |

To stop a run: `pkill -f run_ft.sh; pkill -f "mlx_lm lora"; pkill -f compare_models.py`.
This doesn't touch the live site or the other project's job.

## 5. Decommission the M2

Do this **after steps 1 and 2 succeed**. Run these commands **on the M2**:

```bash
rm -rf ~/GitHub/metalsql                                                # 946 MB, including .venv
rm -rf ~/.cache/huggingface/hub/models--keXjos--Qwen3.8-9B-mlx-4Bit     # 4.7 GB
rm -rf ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-9B-MLX-4bit   # 5.6 GB
rm -rf ~/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit   # 2.1 GB, skip if another M2 project uses it
rm -f  "$(awk '/^credentials-file:/ {print $2}' ~/.cloudflared/metalsql-config.yml)" ~/.cloudflared/metalsql-config.yml   # tunnel credentials + config
rm -rf ~/Library/Logs/metalsql
rm -rf ~/.claude/projects/-Users-praponb-GitHub-metalsql               # Claude memory, already copied to the mini
```

The mini has its own tunnel credentials file (`~/.cloudflared/<tunnel-id>.json`, checked on
2026-11-30), so removing the M2's copy is safe.

**Do not** do any of these. The mini uses all of them:

- `cloudflared tunnel delete metalsql`
- Change the `metalsql.praponb.com` DNS record or the Cloudflare Access application.
- Edit or delete `~/.cloudflared/config.yml` on either Mac. It belongs to a different tunnel.

## Reference: where things live on the mini

| What | Where |
| --- | --- |
| Repo (live checkout) | `~/GitHub/metalsql`, branch `b_pbv_main` |
| App settings and password | `~/GitHub/metalsql/.env` (git-ignored, chmod 600) |
| Services | `/Library/LaunchDaemons/com.praponb.metalsql.plist`, `com.praponb.cloudflared-metalsql.plist` |
| Tunnel config | `~/.cloudflared/metalsql-config.yml` → 127.0.0.1:8503 |
| Logs | `~/Library/Logs/metalsql/` |
| Deployment docs | `deploy/macmini/README.md` |
| Evaluation and fine-tuning docs | `eval/README.md` |
| Fine-tune bundle and results | `~/metalsql_ft_bundle/` |
| Claude memory | `~/.claude/projects/-Users-praponb-GitHub-metalsql/memory/` |

## Checklist

- [ ] 1. Live site checks pass
- [ ] 2. PR #4 merged, checkout on latest `main`, `origin/b_pbv_main` pushed, 55 tests pass
- [ ] 3. `claude` starts in `~/GitHub/metalsql` and knows the project
- [ ] 4. Fine-tune finished; results reviewed (and committed, if you want them in git)
- [ ] 5. M2 cleaned up (about 13.5 GB freed)
