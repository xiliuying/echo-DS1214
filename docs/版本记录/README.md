# 版本记录与实验边界

本目录统一记录本项目每个开发阶段做了什么、对应的 GitHub 分支/提交/标签，以及该阶段在本机、GitHub 和服务器上的状态。源代码和测试仍放在仓库正常目录中，Git commit 保存每个版本的完整文件快照。本目录不复制代码副本，避免出现“记录里的版本”和真正代码不一致。

## 版本总览

| 阶段 | 提交 | GitHub 分支 | 标签 | 主要内容 | 服务器状态 |
|---|---|---|---|---|---|
| 仓库起点 | [`9ab0a62`](https://github.com/xiliuying/echo-DS1214/commit/9ab0a6246e205a969ce6d1389e13236d093f0492) | `main` | `baseline-initial-2026-12-16` | 只有初始 README | 无服务器部署 |
| 配置预检与初步调研 | [`7b2a69d`](https://github.com/xiliuying/echo-DS1214/commit/7b2a69d6bbf88661982e390ef1b3886b5bdf00e6) | `feat/v41-cache-address-plan` 的祖先提交 | `checkpoint-config-preflight-2026-12-16` | 中文调研、上游版本 pin、配置检查器、fixture、4 个单测 | 曾把轻量检查文件放到 `/data/gbw/echo_ds1214_adapt` 并测试；未部署 SGLang/ECHO 源码或运行环境 |
| 架构调研补充 | [`014402f`](https://github.com/xiliuying/echo-DS1214/commit/014402f65def00ed03f8b7f38548dc86e3cc3619) | `feat/v41-cache-address-plan` 的祖先提交，本机 `main` 也指向此提交 | 无 | 补充 V3/V3.2 空间估算、V4.1 缓存布局和版本流程 | 无服务器操作 |
| 地址规划原型 | [`0527ea8`](https://github.com/xiliuying/echo-DS1214/commit/0527ea8446a3ae3e197d45f5eacc9eaef465d1eb) | `feat/v41-cache-address-plan` | `checkpoint-v41-cache-address-plan-2026-12-16` | 低比例 KV owner、稀疏位置至物理槽位映射、miss 规划；增加 5 个测试 | 只在本机；没有同步到服务器 |
| 原型检查点记录 | [`21e78a7`](https://github.com/xiliuying/echo-DS1214/commit/21e78a7230b6c83a71869a2311850c025486c4f8) | `feat/v41-cache-address-plan` | 无 | 记录原型测试、版本状态和首次推送认证问题 | 无服务器操作 |
| 首次发布分支 | [`17c23b9`](https://github.com/xiliuying/echo-DS1214/commit/17c23b9825e90448e2f53042009f97c0b3e05fca) | `feat/v41-cache-address-plan` | 分支携带上面的检查点标签 | 更新 README 和发布状态。设备码授权后推送分支及标签 | 无服务器操作 |
| 版本台账与部署说明 | [`fb53439`](https://github.com/xiliuying/echo-DS1214/commit/fb534390888eb7812cd3f64001057fec338202d3) | `feat/v41-cache-address-plan` | 无 | 建立本目录的分阶段版本记录，说明本地/GitHub/服务器边界和服务器部署流程 | 无服务器操作；SSH 复核超时 |
| 台账索引核对 | [`cf5bd15`](https://github.com/xiliuying/echo-DS1214/commit/cf5bd15e362eb711c7f272e5b3aa97bd78c62500) | `feat/v41-cache-address-plan` | 无 | 单独提交索引表，便于从阶段记录定位台账归档点 | 无服务器操作 |
| 服务器源码预检部署 | [`c915b0f`](https://github.com/xiliuying/echo-DS1214/commit/c915b0fa831ae140b2e99b0f72e0cfb71acd2202) | `feat/v41-cache-address-plan` | 无 | 部署固定源码归档到独立目录；fixture 和实际模型配置预检通过，9 个单测通过 | 已部署到 `/data/gbw/echo_ds1214_adapt/source/echo-DS1214-c915b0f/`。没有 PyTorch/SGLang、模型推理或卸载测试 |
| ds1214 Blackwell 无卸载短测基线 | [`9c6f87b`](https://github.com/xiliuying/echo-DS1214/commit/9c6f87b851ab5a8d560d86de8546f255d8fe6d2c) | `feat/v41-cache-address-plan` | `baseline-ds1214-sm120-fallback-2026-12-17` | 安装锁、Python 头文件路径、小型 Triton smoke、SM120 PyTorch/Triton indexer 回退、GSM8K 10 题结果。详见 [v7 阶段记录](v7-ds1214-sm120无卸载基线.md) | 对应服务脚本与回退 hook 已部署到 `/data/gbw/echo_ds1214_adapt/`。短测 10/10，当前服务已停止。原生 DeepGEMM 路径仍触发 `t.is_cuda()` |
| RULER 长输入基线 | [`bb192cc`](https://github.com/xiliuying/echo-DS1214/commit/bb192ccd5d1b4160122081ddcf18eab05e572170) | `test/ruler-long-context` | `baseline-ds1214-ruler-sm120-2026-12-17` | [v8 记录](v8-RULER长上下文基线.md)包括官方出题、限时启动、流式测量和结果核验 | 4K、16K、32K 各四题，首轮与同题复测各 12/12。已停服 |
| SM120 调度表诊断和 RULER 128K | [`9a89476`](https://github.com/xiliuying/echo-DS1214/commit/9a89476375ae31e5408e293c7cba5d8b9ad4e959) | `test/sm120-deepgemm-ruler128k` | `baseline-ds1214-sm120-dg-ruler128k-2026-12-18` | [v9 记录](v9-DeepGEMM诊断与128K基线.md) 包括前置提交 3eb58a6 和 af5e210、单算子复现、开关与回退对照 | 原安装包和模型不变，实验范围仅无卸载 |
| v9 补充阅读 | [`8f0e14e`](https://github.com/xiliuying/echo-DS1214/commit/8f0e14eb2d9737e93b96769b79534d0cea8501c5) | `test/sm120-deepgemm-ruler128k` | 未新增标签 | [ds1214 设计架构说明](../ds1214设计架构说明.md) 及两张图。根据 [f01bc36 的报告](https://github.com/xiliuying/echo-DS1214/commit/f01bc36572fabefe1ef5089d6124765c1cdc37d1) 和既有采样记录复核 128K 显存 | 仅文档，未连接服务器，未新增实验 |
| 四路容量和 KV 访问轨迹 | [`7ac40c3`](https://github.com/xiliuying/echo-DS1214/commit/7ac40c34b15ae9b6e1b9a97475938a2dd39d2d7b) | `study/ds1214-kv-reuse` | `study-ds1214-kv-reuse-2026-12-18` | [v10 记录](v10-容量与KV复用.md) 记载容量、采样和离线回放三个提交 | 容量组 5e5561c，采样组 5e5c047，均已停止，未卸载 |

服务器部署步骤另见[v6 服务器源码预检部署记录](v6-服务器源码预检部署.md)。

以上链接固定到 commit，适合作为复现和审阅入口。本文件自身的提交会追加在上述最新阶段之后，不会改写这些历史记录。

## 当前 Git 状态

最新研究分支为 [study/ds1214-kv-reuse](https://github.com/xiliuying/echo-DS1214/tree/study/ds1214-kv-reuse)，从 v9 归档提交 597b85d 分出。代码标签指向 7ac40c3，报告独立提交。以下记录保留此前快照。

2026-12-18 从 310680f 分出 [test/sm120-deepgemm-ruler128k](https://github.com/xiliuying/echo-DS1214/tree/test/sm120-deepgemm-ruler128k)。代码检查点为 9a89476，实验报告随后提交。下文为 12 月 17 日及之前的快照。

RULER 实验从 `feat/v41-cache-address-plan` 的 [2300508](https://github.com/xiliuying/echo-DS1214/commit/2300508d8f0da6dc48296fbd27ccd8dd8ba11ba0) 分出 [test/ruler-long-context](https://github.com/xiliuying/echo-DS1214/tree/test/ruler-long-context)。代码和标签固定在 bb192cc，分支后续提交包含文档和结果。下面记录早期功能分支的发布历史。

台账归档提交 `fb53439` 和随后单独整理索引的提交 `cf5bd15` 均已推送到 GitHub 的 `feat/v41-cache-address-plan`。功能分支包含初始仓库、配置预检、架构调研和地址规划原型。GitHub `main` 仍指向初始提交 `9ab0a62`，这些改动尚未合并。当前分支头可以从[GitHub 功能分支页面](https://github.com/xiliuying/echo-DS1214/tree/feat/v41-cache-address-plan)查看。本机另有 `main` 分支指向 `014402f`，比远端 `main` 多两个提交。

截至 2026-12-17，SM120 无卸载基线提交 `9c6f87b851ab5a8d560d86de8546f255d8fe6d2c` 与标签 `baseline-ds1214-sm120-fallback-2026-12-17` 已发布到 GitHub。版本台账提交 `b110ad6` 后追加发布说明提交 `7f0f7f02b7f443cb7de6d6ee79b99c9a8377c230`，该提交已核对并发布到功能分支。Git Smart HTTP push 连续被网络重置后，使用 GitHub Git Data API 上传了相同 blob/tree/commit 对象并核对了提交 SHA，没有改写提交历史。远端 `main` 仍未合并这些研究改动。

后续每次修改按以下方式记录：

1. 先确认所在功能分支和工作区状态。
2. 一个清晰的小改动做成一个提交，提交信息说明改动目的。
3. 通过测试后创建或更新有意义的检查点标签。
4. 在本目录新增一份阶段记录，写清提交 SHA、基线 SHA、改动文件、测试命令/结果和部署范围。
5. 将提交推到对应 GitHub 分支，再核对远端 SHA。
6. 只有明确决定发布时才合并到 `main`。服务器部署是独立步骤，不随 GitHub push 自动发生。

## 服务器部署记录

12 月 18 日 [v9 诊断与长测](v9-DeepGEMM诊断与128K基线.md) 新增独立目录 scripts/dg_probe 和按配置分组的实验归档。12 月 17 日的 [RULER 实验](v8-RULER长上下文基线.md) 在 v7 隔离环境增量部署了四个独立脚本，服务器留下两轮原始结果和校验文件。下面是早期实验的部署记录。

固定提交 `c915b0f` 的项目源码快照和 9 个预检单测记录仍保留在 `/data/gbw/echo_ds1214_adapt/source/` 与 `logs/`。此后已安装隔离的 SGLang/PyTorch 运行环境，并完成无卸载短测。当前权重仍只读复用，ECHO runtime 适配和 KVCache 卸载尚未开始。本次 SM120 回退基线的固定本机版本为 `9c6f87b851ab5a8d560d86de8546f255d8fe6d2c`，检查点标签为 `baseline-ds1214-sm120-fallback-2026-12-17`。

环境准备、失败尝试、成功短测、GPU 采样、逐题 JSON、回退 hook 和服务停止记录都保存在 `/data/gbw/echo_ds1214_adapt/`。服务器当前目录用途见[服务器 GBW 工作区说明](服务器GBW工作区说明.md)，过程和下一步见[本地开发与服务器部署说明](本地开发与服务器部署说明.md)。
