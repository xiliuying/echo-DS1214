# 服务器 `/data/gbw` 工作区说明

## 安全边界

本项目在服务器上的新增环境、日志、数据、缓存和源码均放在 `/data/gbw`。模型权重位于已有的 `/data/gbw/models/DeepSeek-V4.1-Flash-1214/hf/`，作为只读输入复用，没有复制。没有进入、读取或修改 `/data/zwb`。

## 当前目录用途

| 目录 | 用途 |
|---|---|
| `/data/gbw/echo_ds1214_adapt/scripts/kv_study/` | [v10](v10-容量与KV复用.md) 的 5e5561c 和 5e5c047 两套固定启动及观察脚本 |
| `/data/gbw/echo_ds1214_adapt/results/kv_study/ruler/niah_multikey_2/` | 小池、大池和单路轨迹，按配置及 UTC 运行号分开 |
| `/data/gbw/echo_ds1214_adapt/logs/kv_study/` | 每次控制器脚本、客户端日志和 archives 校验归档 |
| `/data/gbw/envs/ds1214-sglang-a9f821e-baseline-20261217/` | 隔离的 Python/SGLang/PyTorch 运行环境 |
| `/data/gbw/cache/deepseek-v4.1-flash-1214/` | Triton、CUDA、Torch、FlashInfer 等模型运行与编译缓存 |
| `/data/gbw/datasets/gsm8k/` | GSM8K 数据集 |
| `/data/gbw/datasets/ruler/db43f92/` | 固定版本 RULER 源码、出题依赖及 ds1214-s42 五档原题 |
| `/data/gbw/echo_ds1214_adapt/scripts/ruler/` | 出题、限时启动、流式测量和原始数据核验 |
| `/data/gbw/echo_ds1214_adapt/logs/baseline/ruler/niah_multikey_2/` | 数据生成与启动记录 |
| `/data/gbw/echo_ds1214_adapt/results/baseline/ruler/niah_multikey_2/ctx40960-tp8-sm120-torch/` | 每次运行的服务日志、GPU 采样和逐题请求与回复 |
| `/data/gbw/echo_ds1214_adapt/source/` | 固定提交的上游/项目源码快照 |
| `/data/gbw/echo_ds1214_adapt/scripts/` | 配置预检、SGLang 启动和 GSM8K 评测脚本 |
| `/data/gbw/echo_ds1214_adapt/compat/sm120_torch_indexer/` | 显式 opt-in 的 SM120 indexer 回退钩子 |
| `/data/gbw/echo_ds1214_adapt/configs/` | 版本锁定和无凭据实验配置 |
| `/data/gbw/echo_ds1214_adapt/vendor/python312-dev/` | 只解包使用的 Triton Python 开发头文件包 |
| `/data/gbw/echo_ds1214_adapt/logs/` | 服务日志、GPU 采样和阶段记录 |
| `/data/gbw/echo_ds1214_adapt/results/baseline/` | 原始模型基线结果 |
| `/data/gbw/echo_ds1214_adapt/artifacts/` | 固定源码归档和启动配置历史副本 |

## 12 月 18 日新增目录

- `/data/gbw/echo_ds1214_adapt/scripts/dg_probe/` 存放独立诊断和实验脚本。
- `/data/gbw/echo_ds1214_adapt/logs/baseline/sm120-20261218/` 保存各次控制脚本、执行记录、原始出题及小算子日志、诊断阶段源码和归档。
- `/data/gbw/echo_ds1214_adapt/results/baseline/ruler/niah_multikey_2/` 下用 ctx8192 和 ctx139264 开头的不同配置目录，按 UTC 时间编号区分。详见 [v9](v9-DeepGEMM诊断与128K基线.md)。
- `/data/gbw/datasets/ruler/db43f92/ds1214-s42/` 在原三档基础上追加 65536 和 131072，原文件保留。

## 12 月 17 日长输入与短输入实验

长输入的配置、版本和复现步骤见 [v8 RULER](v8-RULER长上下文基线.md)。下面保留 v7 短输入实验的状态。

- 对应本机版本为提交 `9c6f87b851ab5a8d560d86de8546f255d8fe6d2c`，GitHub 检查点标签为 `baseline-ds1214-sm120-fallback-2026-12-17`。代码与版本说明已发布到 `feat/v41-cache-address-plan`。
- SGLang `1.0.0`、PyTorch `2.14.1+cu130`、Triton `3.8.0`、sgl-deep-gemm `0.2.9` 的隔离环境已准备好。
- GSM8K 前 10 题短测在 8 张 RTX PRO 6000 Blackwell（SM120）上完成，回退路径下精确匹配 10/10，平均请求延迟 5.9371 秒，每卡观测到的显存峰值 68,621 MiB。
- 未修改的 SGLang DeepGEMM indexer 启动预热报 `t.is_cuda()` 断言。原始失败日志和具体调用栈已保留。
- 短测通过明确的 SM120 PyTorch/Triton FP4 indexer 回退钩子完成。模型权重未改，SGLang wheel 未改，没有启用 ECHO 或 KVCache 卸载。该结果不是未修改 SGLang 的原生性能数据。
- 短测后已停止本次服务，端口 30000 已释放。后续要运行时应重新检查 GPU 和端口状态。
- Python 开发头文件的服务器解释器补丁级别为 `.17`，可用头文件包为 `.18`。CUDA/Triton 小算子通过，但精确匹配的开发包仍是后续可复现性改进项。

阶段明细和日志入口见 `/data/gbw/echo_ds1214_adapt/logs/2026-12-17-ds1214-baseline-result.md`。
