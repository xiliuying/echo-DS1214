# v9 · SM120 DeepGEMM 诊断与 RULER 128K 无卸载基线

[分支 test/sm120-deepgemm-ruler128k](https://github.com/xiliuying/echo-DS1214/tree/test/sm120-deepgemm-ruler128k) 从 v8 文档归档 [310680f](https://github.com/xiliuying/echo-DS1214/commit/310680f62468cc5b7e8ef34251ed919b6e90f98e) 分出。旧分支和 main 保留原状。

| 代码节点 | 变动 | 服务器实测对应关系 |
|---|---|---|
| [3eb58a6](https://github.com/xiliuying/echo-DS1214/commit/3eb58a6c58ff6c992474d2c5949d25b57f4c52af) | 增加进程内观察、独立启动、长题生成和测量 | 8K 默认与官方参数对照。脚本归档在本次远端日志的 diagnostic-code |
| [af5e210](https://github.com/xiliuying/echo-DS1214/commit/af5e2101db691793e7b8eeb1f8f1a31275c40352) | 增加单变量复现、物理存储去重、待配对状态和复算 | isolate.py 及首次官方参数五档测试。脚本归档在 long-code |
| [9a89476](https://github.com/xiliuying/echo-DS1214/commit/9a89476375ae31e5408e293c7cba5d8b9ad4e959) | 为独立显存诊断增加 PyTorch 统计和单测 | 分配器诊断、同配置回退组及纯启动检查。分配器记录只在 memory 模式启用 |

[代码检查点标签](https://github.com/xiliuying/echo-DS1214/tree/baseline-ds1214-sm120-dg-ruler128k-2026-12-18) 固定在 9a89476。报告另行提交。各运行的 inputs.sha256 记录启动时已有的脚本，诊断初期新增的客户端和后续复算脚本按上表核对。所有脚本均位于 [scripts/dg_probe](../../scripts/dg_probe/)，复用 [v8](v8-RULER长上下文基线.md) 的守护脚本、数据准备方法、流式计时及 SSE 核验。模型与已安装的推理库均未改动。14 项本机单测通过，含 3 项新增池统计测试。

- [DeepGEMM 诊断](../实验结果/2026-12-18-SM120-DeepGEMM诊断.md) 说明老模型的区别、空调度表证据与开关作用。
- [64K 和 128K 基线](../实验结果/RULER/niah_multikey_2/2026-12-18-64K-128K.md) 记录配置、时间、正确性、缓存分配和分配器差异。
- 原始服务器结果按 `/data/gbw/echo_ds1214_adapt/results/baseline/ruler/niah_multikey_2/<配置>/<UTC时间>/` 分开。服务进程各自记录 server.log、启动参数 launch.sh、GPU 采样和开始结束状态。带观察器的运行有 observer-*.jsonl。各阶段指令、数据生成、单变量日志与归档在 `/data/gbw/echo_ds1214_adapt/logs/baseline/sm120-20261218/`。
- 本机完整副本只放在工作区的“echo测试文档/测试中日志记录文档/原始结果”中。运行结果按 RULER/niah_multikey_2/配置/运行号保存，通用诊断文件和压缩包放在 DeepGEMM/20261218 下。工作区根目录的文档索引提供逐项链接。仓库只提交代码和整理后的结果。

## 用已有模型环境复现

以下是实验服务器的命令。先确认 8 卡空闲、30000 无监听，使用指定项目内已有 v7 和 v8 文件，不会清空历史数据。客户端仅访问本机回环端口。复现时用全新运行编号，已有归档无需重新生成题目。

```bash
cd /data/gbw
B=$PWD
A=$B/echo_ds1214_adapt
V=$B/envs/ds1214-sglang-a9f821e-baseline-20261217
D=$B/datasets/ruler/db43f92
M=$B/models/DeepSeek-V4.1-Flash-1214/hf
T=$A/scripts/dg_probe
J=$A/logs/baseline/sm120-20261218
export XDG_CACHE_HOME=$B/cache/deepseek-v4.1-flash-1214
export HOME=$XDG_CACHE_HOME/home HF_HOME=$B/cache/huggingface
export TMPDIR=$B/tmp/deepseek-v4.1-flash-1214
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```

**出题**。只在两档长数据都不存在时调用。脚本拒绝覆盖已有文件。v8 的 4K 至 32K 题目直接复用。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$D/deps" "$V/bin/python" "$T/prepare_long.py" "$D" "$M"
```

**调度表单变量验证**。仅使用一张空闲卡，先复用原启动器的环境设置部分，不启动服务。每次应输出两次断言与两次有限数值结果。

```bash
(
  source <(sed '/^exec /,$d' "$A/scripts/start_ds1214_baseline.sh")
  CUDA_VISIBLE_DEVICES=0 "$V/bin/python" "$T/isolate.py"
)
```

**测量服务**。每次只运行一种模式。默认示例重现官方参数及回退组的同题对照流程。等控制器退出且 GPU 与端口释放后，才能更换模式。控制器设 25 分钟时限，运行目录写 STOP 可提前结束自己的服务。它在启动前检查 8 卡和端口两次，资源占用时会退出。

```bash
(
  set -e
  mode=flag
  ctx=139264
  ctl="$J/reproduce-$(date -u +%Y%m%dT%H%M%SZ).log"
  "$V/bin/python" -u "$T/start.py" "$mode" "$ctx" > "$ctl" 2>&1 &
  controller=$!
  sleep 6
  O=$(sed -n '2p' "$ctl")
  test -n "$O" && test -f "$O/server.pid" || exit 1
  trap 'touch "$O/STOP"' EXIT
  "$V/bin/python" -u "$T/bench.py" "$O" "$D/ds1214-s42" \
    4096 16384 32768 65536 131072 --repeat --stop > "$O/run.log" 2>&1
  wait "$controller"
  "$V/bin/python" "$T/audit.py" "$O"
)
```

| 设置 | 复现所需调整 |
|---|---|
| `flag 139264` | 上述五档两轮，观察调度表与缓存实际分配 |
| `torch 139264` | 上述示例只改 mode，使用项目 v7 索引回退，不加官方开关 |
| `memory 139264` | 将客户端整条命令换为 `"$V/bin/python" -u "$T/sample_memory.py" "$O" "$D/ds1214-s42" > "$O/run.log" 2>&1`。停服后再跑 `"$V/bin/python" "$T/memory_stats.py" "$O"` |
| `flag 8192` 或 `clean 8192` | 客户端只保留 `4096 --stop`。前者带参数观察，后者移除 PYTHONPATH，不注入项目钩子 |
| `default 8192` | 复现未加开关的失败，只运行控制器并查看日志。该配置预期在服务就绪前退出，不能得到请求性能数字 |

**离线复核**。在本机项目仓库中可用 `python scripts/dg_probe/audit.py <已解压的运行目录>`。脚本从原始 SSE、请求、服务日志、观察文件重新计算 summary.json 和 samples.csv，分配器运行另用 memory_stats.py。用副本复算，避免因平台换行差异影响旧清单校验。样本级派生表保存 estimated_history_bytes，该值根据实际页宽和峰值槽位估算，不含滑动窗口与待配对状态。

**回滚**。停服后用原封存的 v7 或 v8 启动方式即可恢复旧实验，两个旧脚本和兼容钩子均未覆盖。代码可在干净工作区切回 test/ruler-long-context 或查看相应标签。无需卸载软件包、修改系统 Python、改写 main 或处理模型权重。
