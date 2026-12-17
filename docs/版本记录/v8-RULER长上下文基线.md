# v8 · NVIDIA RULER 长上下文无卸载基线

| 项目 | 记录 |
|---|---|
| 基于 | [短测归档后的 2300508](https://github.com/xiliuying/echo-DS1214/commit/2300508d8f0da6dc48296fbd27ccd8dd8ba11ba0) |
| 新分支 | [test/ruler-long-context](https://github.com/xiliuying/echo-DS1214/tree/test/ruler-long-context) |
| 实测代码 | [bb192ccd5d1b4160122081ddcf18eab05e572170](https://github.com/xiliuying/echo-DS1214/commit/bb192ccd5d1b4160122081ddcf18eab05e572170) |
| 复现标签 | [baseline-ds1214-ruler-sm120-2026-12-17](https://github.com/xiliuying/echo-DS1214/tree/baseline-ds1214-ruler-sm120-2026-12-17) 指向测试代码，报告随后单独提交 |
| 报告 | [RULER niah_multikey_2 · ctx40960 · TP8 + EP8 · SM120 回退](../实验结果/RULER/niah_multikey_2/2026-12-17-ctx40960-tp8-sm120-torch.md) |
| 兼容性 | [默认推理流程和 SM120 问答](../SM120与运行环境答疑.md) |

## 改动和验证

- 新增 [scripts/ruler](../../scripts/ruler/) 四个文件。prepare.py 直接调用固定版本的 RULER 出题程序。serve.sh 从 v7 脚本生成本次长测启动文件，并限制服务时长。measure.py 按序发送单轮流式请求，保留响应原文和对应日志字节区间。summarize.py 从原始文件核对请求、答案、计数和缓存统计，输出逐题 CSV 与汇总 JSON。
- 增加 [tests/test_ruler.py](../../tests/test_ruler.py)，覆盖缓存峰值提取、响应不完整、统计不一致和数字子串误命中。执行 `python -m unittest discover -s tests -v`，本机 11 项通过。Shell 文件用 LF 以便 Linux 运行。
- 服务器只增量上传四个文件至 `/data/gbw/echo_ds1214_adapt/scripts/ruler/`。长测保留本次脚本、旧启动器、模型配置、分词器和依赖锁的校验值。未覆盖 v7 脚本、模型、环境或旧报告。
- 项目记录在新分支，保留原功能分支和 main。Git 常规推送发生连接重置，沿用 GitHub Git Data API 发布，核对树和提交 SHA，随后从远端取回分支验证。数据、响应、完整服务日志只保留在实验服务器和本机归档。

## 复现流程

先检查[服务器目录](服务器GBW工作区说明.md)和报告中的散列。以下命令用于已有实验环境，权限和路径限制沿用 v7，所有工作目录均在 `/data/gbw`。若只需核对数字，直接使用最后的汇总脚本，无需占用 GPU。

```bash
cd /data/gbw
A=$PWD/echo_ds1214_adapt
D=$PWD/datasets/ruler/db43f92
M=$PWD/models/DeepSeek-V4.1-Flash-1214/hf
V=$PWD/envs/ds1214-sglang-a9f821e-baseline-20261217
export HOME=$PWD/cache/deepseek-v4.1-flash-1214/home
export XDG_CACHE_HOME=$PWD/cache/deepseek-v4.1-flash-1214
export TMPDIR=$PWD/tmp/deepseek-v4.1-flash-1214
export HF_HOME=$PWD/cache/huggingface HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```

已有验证集时直接使用原文件。需要从头出题时，给 D 另选空目录，按报告的版本把官方 ZIP 的顶层目录解到 D/source/、四个依赖 wheel 解到 D/deps/。确认目标文件不存在后再运行下面的命令。脚本会拒绝覆盖已生成的数据。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$D/deps" "$V/bin/python" \
  "$A/scripts/ruler/prepare.py" "$D" "$M"
```

服务退出受 20 分钟总时限约束。检查卡和端口空闲后在同一终端运行下列命令。每次分配独立目录，控制脚本内部也会检查两次。首次编译过久若健康检查超时，先查 server.log 和 run.log，确定没有发出评测请求才可单独重试客户端。已写入的长度子目录不会被静默覆盖。

```bash
(
  set -e
  cd "$A"
  launchlog="$A/logs/baseline/ruler/niah_multikey_2/launch-$(date -u +%Y%m%dT%H%M%SZ).log"
  bash scripts/ruler/serve.sh > "$launchlog" &
  controller=$!
  sleep 6
  O=$(head -1 "$launchlog")
  test -n "$O" && test -f "$O/server.pid" || exit 1
  trap 'touch "$O/STOP"' EXIT
  "$V/bin/python" -u scripts/ruler/measure.py "$D/ds1214-s42" "$O" > "$O/run.log" 2>&1
  mkdir "$O/replay"
  ln "$O/server.log" "$O/replay/server.log"
  ln "$O/gpu.csv" "$O/replay/gpu.csv"
  "$V/bin/python" -u scripts/ruler/measure.py "$D/ds1214-s42" "$O/replay" > "$O/replay/run.log" 2>&1
  touch "$O/STOP"
  wait "$controller"
  "$V/bin/python" scripts/ruler/summarize.py "$O"
  "$V/bin/python" scripts/ruler/summarize.py "$O/replay"
)
```

对完整归档复算时，运行 `python scripts/ruler/summarize.py <本次运行目录>`，该步骤会重写派生的 samples.csv 与 summary.json。为保留校验清单，可先复制一份原始归档再复算。

## 如何退回

停止本次服务只需在本次运行目录放置 STOP 文件，控制脚本会终止它自己创建的服务和采样进程。复核端口与显存后，再按 [v7](v7-ds1214-sm120无卸载基线.md) 的方式启动 8K 短测即可。代码复查可用 `git show bb192cc`，回到上一阶段可在工作区干净时切换到 `feat/v41-cache-address-plan` 或签出 v7 标签。无需清除权重、缓存、历史结果或改写任何分支。
