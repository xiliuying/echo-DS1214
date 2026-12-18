# v10 · 四路容量对照和逐层 KV 复用

[实验报告](../实验结果/RULER/niah_multikey_2/2026-12-18-容量与KV复用.md) · [汇报图](../图示/ds1214-kv-reuse.png) · [实验分支](https://github.com/xiliuying/echo-DS1214/tree/study/ds1214-kv-reuse) · [分析代码标签](https://github.com/xiliuying/echo-DS1214/tree/study-ds1214-kv-reuse-2026-12-18)

从 [v9 文档归档 597b85d](https://github.com/xiliuying/echo-DS1214/commit/597b85d6f2fa0bd7e046f37c6ba63502a77d0544) 分出 `study/ds1214-kv-reuse`。本次没有修改权重、SGLang 包和前几轮的服务脚本。

| 提交 | 用途 | 位置 |
|---|---|---|
| [5e5561c](https://github.com/xiliuying/echo-DS1214/commit/5e5561ccd5489b8e0a592a0ed2e866707477d7b7) | 限时启动、切换池大小、同时发送四题 | 服务器 `scripts/kv_study/5e5561c/run.py`，两次容量组 |
| [5e5c047](https://github.com/xiliuying/echo-DS1214/commit/5e5c047a6e15e6f7808b6e1d3c13d6ee88f26a90) | 逐层观察解码、四档标准检索与两条延长输出 | 服务器 `scripts/kv_study/5e5c047/`，采样组 |
| [7ac40c3](https://github.com/xiliuying/echo-DS1214/commit/7ac40c34b15ae9b6e1b9a97475938a2dd39d2d7b) | 核对归档，重建压缩位置，分析相邻步、跨组和池预算，离线 LRU 回放 | 本机 [analyze.py](../../scripts/kv_study/analyze.py) 与 [新增 6 个单测](../../tests/test_kv_study.py)，共 20 个单测通过 |

## 怎样复算已有结果

模型环境和数据沿用 [v9](v9-DeepGEMM诊断与128K基线.md)。原始数据集中在本机工作区 `echo测试文档/测试中日志记录文档/原始结果/KV复用/RULER/niah_multikey_2/`，服务器上从 `/data/gbw/echo_ds1214_adapt/results/kv_study/ruler/niah_multikey_2/` 开始。分别接下列目录。压缩包、日志和原始位置仅作实验归档，仓库里保留脚本、报告和图。

| 配置目录和运行号 | 压缩包 SHA-256 |
|---|---|
| `ctx139264-pool139264-bs4-tp8-sm120-flag-small/20261218T090325Z` | `2eadbf30673a5eace83540d0b63885e1608b119fdb994613e11473dda14e8387` |
| `ctx139264-pool557056-bs4-tp8-sm120-flag-wide/20261218T090553Z` | `5543e6e22c0e77869f169f09b34e2993fd49d8e0b224f99b82bca6467ba9438e` |
| `ctx139264-pool139264-bs1-tp8-sm120-flag-trace/20261218T090956Z` | `3bc737a585d7aabb3b07ab9481b6c0b604653d1bd92422f351ff2267db4a5ba4` |

每个运行目录有 `launch.sh`、`controller.sh`、`inputs.sha256`、`server.log`、`gpu.csv`、`observer-*.jsonl`、客户端日志、逐题原始请求和响应、停服记录和 `SHA256SUMS`。采样组另含 `steps-1940215.jsonl`。每个组的 `group.json` 和 `end.json` 给出日志字节范围。多请求组应按整个范围检查，单个客户端看到的日志会混有其他请求。两条 extended 记录为非流式响应。

在本机仓库根目录，使用 Python 标准库即可复核。输入目录每种配置只放一个带 DONE 的运行，复算时输出到新目录。

```powershell
python -B -X utf8 -m unittest discover -s tests -v
$data = "../echo测试文档/测试中日志记录文档/原始结果/KV复用/RULER/niah_multikey_2"
$out = "../tmp/kv-check-" + (Get-Date -Format yyyyMMdd-HHmmss)
python -B -X utf8 scripts/kv_study/analyze.py $data $out
```

- `capacity.csv` 记录实际同时解码、排队、首段、首题和整批用时，`samples.csv` 为四路组逐题成绩和预热。`pools.json` 含每卡底层字节、容量和启动预算，`pool_forecast.csv` 仅作预算外推。
- `trace_samples.csv` 记录逐题输出、观察步数与纳入步数。`steps.csv` 记录每步并集、页面覆盖和第 20 层与其他组的交集。`adjacent.csv` 的每行是一对相邻步，`same_24` 等表示交集条目数。`reuse.csv` 汇总。
- `lru_steps.csv` 与 `lru.csv` 给出逐步及分档模拟。只有 2,560 和 5,120 两档另有等容量、五组独立的对照。每个请求单独初始化，分别统计两种方法的缺失条数。`1 − 共享缺失总数 / 独立缺失总数` 是报告中的降幅。

## 怎样重跑模型

下面是现有服务器的入口，均使用项目内固定路径和 v7～v9 脚本。每次只选择一个模式，避免占用其他人的资源。启动前控制器两次检查八卡空闲、无计算进程和端口 30000 空闲，服务仅监听环回地址，最长 20 分钟。先确认前一组已写 STOPPED 并释放资源。脚本用 UTC 自动生成新目录。

```bash
cd /data/gbw
export B="$PWD" A="$PWD/echo_ds1214_adapt"
export V="$B/envs/ds1214-sglang-a9f821e-baseline-20261217"
export XDG_CACHE_HOME="$B/cache/deepseek-v4.1-flash-1214"
export HOME="$XDG_CACHE_HOME/home" HF_HOME="$B/cache/huggingface"
export TMPDIR="$B/tmp/deepseek-v4.1-flash-1214"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
umask 027
mode=small
rev=5e5561c
cd "$A/scripts/kv_study/$rev"
ctl="$A/logs/kv_study/$mode-$rev-$(date -u +%Y%m%dT%H%M%SZ).log"
"$V/bin/python" -u run.py "$mode" > "$ctl" 2>&1
```

小池为 `small / 5e5561c`，大池改为 `wide / 5e5561c`，采样改为 `trace / 5e5c047`。最后一种使用独立的进程启动路径，自动加载 [观察器](../../scripts/kv_study/sitecustomize.py)。客户端完成或异常退出都会写 STOP。需要提前停止时只在本次 RUN 行所指的目录写 STOP。旧版本入口和模型都无需恢复。

以下是停服后归档步骤，分析脚本会读取文件校验清单。只在新运行的目录执行一次。

```bash
O=$(sed -n '1s/^RUN //p' "$ctl")
test -n "$O" && test -f "$O/DONE" && test -f "$O/STOPPED" && test ! -e "$O/SHA256SUMS" || exit 1
cd "$O" || exit 1
cp "$ctl" run.log
cp "$A/logs/kv_study/$(basename "$(dirname "$O")")-$(basename "$O").sh" controller.sh
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c --quiet SHA256SUMS
```

本轮结束时三次服务都已停，GPU 和端口已释放。代码标签指向离线分析版本，部署到服务端的脚本以首表两个具体提交为准。
