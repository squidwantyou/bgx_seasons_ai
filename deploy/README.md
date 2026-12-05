# 部署与运行手册（P8）

目标：8 bots / 4 房常驻，独立训练服 8791 + 独立 DB，cgroup 限制在 `bgx-train.slice`，故障自动重启。

## 1. 目录

| 项 | 值 |
|---|---|
| 训练服 | `/opt/bgx/app`（只读复用，不 build） |
| Arena | `/opt/bgx-seasons-ai` |
| 数据 | `/var/lib/bgx-seasons-ai`（750，`bgx:bgx`） |
| 训练 DB | `/var/lib/bgx-train/bgx.db`（`bgx:bgx`） |
| 参数 | `/var/lib/bgx-seasons-ai/policies/seasons-2p` |
| 指标 | `/var/lib/bgx-seasons-ai/arena/metrics.jsonl` |

## 2. 安装

```bash
sudo install -d -o bgx -g bgx -m 750 /var/lib/bgx-train /var/lib/bgx-seasons-ai
sudo install -d -o bgx -g bgx -m 750 /var/lib/bgx-seasons-ai/{accounts,cookies,arena,policies}
sudo install -d -o root -g bgx -m 750 /etc/bgx-seasons-ai

# code + node_modules（node_modules 内的 @bgx/* 软链要换成真实副本）
sudo rsync -a --delete --exclude .git --exclude data --exclude node_modules ./ /opt/bgx-seasons-ai/
sudo rsync -a node_modules/ /opt/bgx-seasons-ai/node_modules/
sudo install -d -o bgx -g bgx /opt/bgx-seasons-ai/vendor
sudo rsync -a --delete /home/squid/DSH_workspace/bgx_seasons/package.json /home/squid/DSH_workspace/bgx_seasons/dist /opt/bgx-seasons-ai/vendor/bgx_seasons/
sudo rsync -a --delete /home/squid/DSH_workspace/boardgamex/packages/game-kit/{package.json,dist} /opt/bgx-seasons-ai/vendor/game-kit/
sudo rsync -a --delete /home/squid/DSH_workspace/boardgamex/packages/protocol/{package.json,dist} /opt/bgx-seasons-ai/vendor/protocol/
sudo rm -rf /opt/bgx-seasons-ai/node_modules/@bgx
sudo install -d /opt/bgx-seasons-ai/node_modules/@bgx
sudo ln -s /opt/bgx-seasons-ai/vendor/bgx_seasons /opt/bgx-seasons-ai/node_modules/@bgx/seasons
sudo ln -s /opt/bgx-seasons-ai/vendor/game-kit /opt/bgx-seasons-ai/node_modules/@bgx/game-kit
sudo ln -s /opt/bgx-seasons-ai/vendor/protocol /opt/bgx-seasons-ai/node_modules/@bgx/protocol

sudo install -m 600 -o root -g bgx deploy/arena.env.example /etc/bgx-seasons-ai/arena.env
sudo install -m 644 deploy/bgx-train.slice deploy/bgx-train.service deploy/bgx-seasons-arena.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bgx-train.service bgx-seasons-arena.service
```

注意：如果 8791 已有手工进程，先停掉再起 `bgx-train.service`；生产 `bgx.service`（8787）不要动。

## 3. 验证

```bash
curl -sf http://127.0.0.1:8791/healthz
systemctl status bgx-train.service bgx-seasons-arena.service
journalctl -u bgx-seasons-arena -f            # 找 policy.canary / arena.batch
tail -f /var/lib/bgx-seasons-ai/arena/metrics.jsonl
systemd-cgtop bgx-train.slice                # RSS / CPU
ls -lh /var/lib/bgx-train/bgx.db             # DB 增长
curl -s -o /dev/null -w '%{time_total}\n' http://127.0.0.1:8787/healthz  # 生产延迟
```

判据：`arena.batch` 的 `failed=0 illegal=0`；`rssMb < 512`；`availableMb >= 300`；生产 healthz p95 无明显变化；DB 增长平缓。

## 4. 故障与暂停

- arena 崩溃：systemd 5s 后重启，`arena/state.json` 从下一 batch 继续。
- RSS 超限：`arena.rss_limit` 后 exit 1，systemd 重启；若连续发生，先 `systemctl stop bgx-seasons-arena`。
- 内存不足：`arena.low_memory` 后暂停 60s；持续低于 300MB 时停 arena，只保留训练服。
- 参数回滚：`pnpm promote --rollback` 后 `systemctl restart bgx-seasons-arena`（重启才重新加载 current）。
- 完全停止：`sudo systemctl disable --now bgx-seasons-arena.service`。

## 5. 24h soak 记录

在目标机执行：

```bash
pnpm arena --minutes 1440 --seed soak --out-dir data/soak
```

或直接依赖 arena 服务跑 24h，用 `metrics.jsonl` 汇总。记录：completed/failed/illegal、RSS 峰值、DB 起止大小、生产 healthz p95、是否人工干预。
