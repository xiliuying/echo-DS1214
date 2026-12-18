# ECHO 适配 DeepSeek-V4.1-Flash-1214

这个仓库用于研究如何把 ECHO 的 KV Cache 主机内存卸载思路接到 DeepSeek-V4.1-Flash-1214（以下简称 ds1214）上。目标是先保证取回的缓存正确，再验证容量和速度，之后才考虑预取、CUDA Graph 等优化。

初次接触这个模型，推荐先读 [ds1214 设计架构说明](docs/ds1214设计架构说明.md)。从一道 13 万 token 的检索题出发，图解局部窗口、长期 KV、跨层共享和两级索引，再用实测页大小算清 128K 时每张卡上有多少历史数据。

## 四路容量和 KV 复用研究

四条 128K RULER 检索请求同时到达时，扩大全长池让同时解码的请求峰值从 1 变成 4，整批约 38 秒完成，尚未触及整卡显存上限。另一次运行逐层记录了选取位置。128K 标准题同一索引层相邻两步平均重合 42.1%。把第 20 层提供的长期 KV 供五组共享，同容量的离线 LRU 回放中，平均缺失条数减少 52.9%。这三次运行都未启用主存或 SSD 卸载。

[容量与复用报告](docs/实验结果/RULER/niah_multikey_2/2026-12-18-容量与KV复用.md) · [组会图](docs/图示/ds1214-kv-reuse.png) · [v10 版本与复现](docs/版本记录/v10-容量与KV复用.md)

## 12 月 18 日进度

在这台 8 × RTX PRO 6000 Blackwell 服务器上，SGLang 1.0.0 默认路径给 DeepGEMM 传入了空调度表。独立算子可重复触发相同断言。给原普通启动命令加上 `--enable-deepseek-v4-fp4-indexer`，即使不加载项目钩子也能启动并回答问题。默认配置仍有问题，未修改安装包。

同一容量下，官方参数组和原 PyTorch/Triton 回退组均完成 RULER 多键检索 4K、16K、32K、64K、128K 五档，首轮和复测各 20/20。128K 复测的首段中位数分别为 9.924、11.370 秒，两组整个服务期间单卡最高显存分别为 79,043、70,539 MiB。两组实测的历史、索引、局部窗口及配对状态底层存储均为每卡 428.92 MiB。小样本、单并发、短回答，未启用任何卸载。

[DeepGEMM 诊断与官方开关](docs/实验结果/2026-12-18-SM120-DeepGEMM诊断.md) · [长输入与显存对照](docs/实验结果/RULER/niah_multikey_2/2026-12-18-64K-128K.md) · [v9 版本及复现](docs/版本记录/v9-DeepGEMM诊断与128K基线.md)

## 12 月 17 日进度回顾

**新增长输入基线**。在同一套 SM120 索引回退配置上，NVIDIA RULER 的 `niah_multikey_2` 子任务按 4K、16K 和 32K 三档各测 4 题。首轮和原题复测均为 12/12，最长实际输入 32,616 token，全长缓存池峰值占用从 4,096 增至 32,768 个槽位。未启用卸载。仅代表这 12 道长输入短回答样本。

[基线总览](docs/ds1214基线测试方案.md) · [RULER 两轮结果与首次额外开销](docs/实验结果/RULER/niah_multikey_2/2026-12-17-ctx40960-tp8-sm120-torch.md) · [SM120 与运行环境答疑](docs/SM120与运行环境答疑.md) · [v8 版本与复现](docs/版本记录/v8-RULER长上下文基线.md)

截至 2026-12-17，已完成固定版本的公开代码调查，并加入只读配置检查和 CPU-only 的低比例缓存地址规划原型。原型覆盖 ds1214 比例 1/2 层的 KV 源层归属、请求内压缩位置到物理槽位换算，以及 miss 槽位清单。9 个单测已在本机和服务器上通过，服务器对现有 ds1214 配置的预检也通过。ds1214 的 SGLang/PyTorch 环境和 GSM8K 短测已完成，**SM120 PyTorch/Triton indexer 回退模式下，GSM8K 前 10 题为 10/10，平均请求延迟 5.94 秒，每卡峰值显存 68,621 MiB。**未修改 SGLang 的 DeepGEMM 索引器在服务预热时触发 `t.is_cuda()` 断言，具体传入张量仍待定位，因此当前结果不是原生未修改 SGLang 的性能成绩。ECHO 运行时适配尚未开始，这组短测没有启用 ECHO 或 KVCache 卸载。上述工作均不代表 ECHO 的主机内存卸载、SSD 卸载或 attention Recall 已正确。

- ECHO 上游当前固定基线：[bc1b75c](https://github.com/sjtu-zhao-lab/ECHO/tree/bc1b75c1000010d0ac6f032ebaac283255c050b1)。其 NSA 识别路径面向 V3/V3.2。
- SGLang 上游当前固定调研点：[a9f821e](https://github.com/sgl-project/sglang/tree/a9f821e2f5ccacf3675aca1befdada47223c60eb)。此版本已有 V4.1 模型代码和 V4 host-pool 组件，可作为调查基础，但不等于 ECHO 的动态稀疏 KV 缓存策略已经移植。
- ds1214 配置固定点：[1589eba](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)。
- 截至本次调查，GitHub 仓库搜索没有返回公开的 ds1214/ECHO 适配项目。检索范围和限制见[架构与上游调研](docs/架构与上游调研.md)，这不排除未公开或未索引的代码。
- 当前地址规划原型已推送到 GitHub 功能分支 [`feat/v41-cache-address-plan`](https://github.com/xiliuying/echo-DS1214/tree/feat/v41-cache-address-plan)，检查点标签为 `checkpoint-v41-cache-address-plan-2026-12-16`。远端 `main` 暂未合并该分支。
- 固定提交 `c915b0f` 的源码快照已部署到服务器 `/data/gbw/echo_ds1214_adapt/source/echo-DS1214-c915b0f/`，归档和 SHA-256、服务器测试结果记在[版本记录](docs/版本记录/README.md)。这只是原型源码部署和 CPU 单测，不是模型运行时部署。
- 无卸载短测代码和结果固定在提交 [`9c6f87b`](https://github.com/xiliuying/echo-DS1214/commit/9c6f87b851ab5a8d560d86de8546f255d8fe6d2c)，检查点标签为 [`baseline-ds1214-sm120-fallback-2026-12-17`](https://github.com/xiliuying/echo-DS1214/tree/baseline-ds1214-sm120-fallback-2026-12-17)。该版本已发布到 `feat/v41-cache-address-plan`，后续版本台账提交为 [`b110ad6`](https://github.com/xiliuying/echo-DS1214/commit/b110ad678094af9ac0914f4d8a9bd327dc259f2d)。

服务器源码快照和早期预检记录分别保存在 `/data/gbw/echo_ds1214_adapt/` 的 `source/`、`artifacts/` 与 `logs/` 中。当前隔离运行环境为 SGLang 1.0.0、PyTorch 2.14.1+cu130、Triton 3.8.0 和 sgl-deep-gemm 0.2.9，依赖冻结清单已纳入仓库的 `configs/ds1214-sglang-a9f821e-baseline-20261217.lock.txt`。GPU 早期被其他任务占满时我们没有加载模型，资源释放后完成了 SM120 回退模式下的 10 题无卸载短测。原始 DeepGEMM 启动错误和回退方式见[基线测试方案](docs/ds1214基线测试方案.md)及[实验结果报告](docs/实验结果/2026-12-17-ds1214-sm120-baseline.md)。

详细调研见[架构与上游调研](docs/架构与上游调研.md)，地址规划原型范围见[适配原型与运行时缺口](docs/适配原型与运行时缺口.md)，版本固定与回滚见[开发、版本和测试流程](docs/开发版本与测试流程.md)。

本轮 ds1214 无卸载运行环境、SM120 回退说明和 GSM8K 短测结果见[基线测试方案](docs/ds1214基线测试方案.md)与[实验结果报告](docs/实验结果/2026-12-17-ds1214-sm120-baseline.md)。

各阶段做了什么、对应哪个本地/GitHub 提交与检查点标签，集中记录在[版本记录目录](docs/版本记录/README.md)。本地开发如何同步到服务器，以及服务器最后一次确认的状态，见[本地开发与服务器部署说明](docs/版本记录/本地开发与服务器部署说明.md)。

## 先运行轻量检查

脚本只使用 Python 标准库，不加载权重，不访问服务器，也不修改模型配置。

```powershell
python scripts/inspect_ds1214_config.py tests/fixtures/ds1214-config.json
python -m unittest discover -s tests -v
```

地址规划原型不依赖 PyTorch 或 CUDA，单测也不加载模型。它只产生 KV 归属和候选 miss 地址，不会拷贝缓存或执行推理。

也可以对服务器上的模型配置只读检查。

```bash
python scripts/inspect_ds1214_config.py /data/gbw/models/DeepSeek-V4.1-Flash-1214/hf/config.json
```

## 当前不支持的承诺

现在还不能称本项目“支持 ds1214 的 ECHO offload”。要达到这个结论，需要 V4.1 baseline 推理、host pool 写入与 Recall、强制 hit/miss 的缓存校验、输出对比，以及图执行和并发测试。正式的每一步和通过条件写在[开发、版本和测试流程](docs/开发版本与测试流程.md)。

## 安全与数据约定

- 服务器实验文件限定在 `/data/gbw`，模型目录按只读输入使用，不触碰其他数据目录。
- 不在仓库提交模型权重、访问密码、token、完整服务器日志或未获许可的数据集。
- 实验按 ECHO、SGLang、模型三个精确版本记录，使用独立分支和补丁，保留可回退的基线提交。

## 参考来源

- [ECHO 论文和作者代码](https://github.com/sjtu-zhao-lab/ECHO)
- [SGLang DeepSeek V4.1 模型实现](https://github.com/sgl-project/sglang/blob/a9f821e2f5ccacf3675aca1befdada47223c60eb/python/sglang/srt/models/deepseek_v4.py)
- [SGLang V4 KV pool](https://github.com/sgl-project/sglang/blob/a9f821e2f5ccacf3675aca1befdada47223c60eb/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py)
- [SGLang V4 host pool](https://github.com/sgl-project/sglang/blob/a9f821e2f5ccacf3675aca1befdada47223c60eb/python/sglang/srt/mem_cache/memory_pool_host.py)
- [V4.1 低比例索引与候选筛选](https://github.com/sgl-project/sglang/tree/a9f821e2f5ccacf3675aca1befdada47223c60eb/python/sglang/srt/layers/attention/dsv4/v41_indexer)
- [ds1214 官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)
