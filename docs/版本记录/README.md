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

服务器部署步骤另见[v6 服务器源码预检部署记录](v6-服务器源码预检部署.md)。

以上链接固定到 commit，适合作为复现和审阅入口。本文件自身的提交会追加在上述最新阶段之后，不会改写这些历史记录。

## 当前 Git 状态

台账归档提交 `fb53439` 和随后单独整理索引的提交 `cf5bd15` 均已推送到 GitHub 的 `feat/v41-cache-address-plan`。功能分支包含初始仓库、配置预检、架构调研和地址规划原型。GitHub `main` 仍指向初始提交 `9ab0a62`，这些改动尚未合并。当前分支头可以从[GitHub 功能分支页面](https://github.com/xiliuying/echo-DS1214/tree/feat/v41-cache-address-plan)查看。本机另有 `main` 分支指向 `014402f`，比远端 `main` 多两个提交。

后续每次修改按以下方式记录：

1. 先确认所在功能分支和工作区状态。
2. 一个清晰的小改动做成一个提交，提交信息说明改动目的。
3. 通过测试后创建或更新有意义的检查点标签。
4. 在本目录新增一份阶段记录，写清提交 SHA、基线 SHA、改动文件、测试命令/结果和部署范围。
5. 将提交推到对应 GitHub 分支，再核对远端 SHA。
6. 只有明确决定发布时才合并到 `main`。服务器部署是独立步骤，不随 GitHub push 自动发生。

## 服务器部署记录

服务器现已在 `/data/gbw/echo_ds1214_adapt/source/echo-DS1214-c915b0f/` 放入固定提交的源码快照，归档保留在 `artifacts/source-archives/`。fixture 和服务器模型配置预检均通过，9 个单测通过。服务器 `source/` 下仍没有完整的 ECHO/SGLang runtime，系统也没有 PyTorch/SGLang。

服务器状态快照及测试过程记录在 `/data/gbw/echo_ds1214_adapt/logs/2026-12-17-state-review.log` 和 `2026-12-17-source-deploy-and-preflight.log`。准确部署边界和后续计划见[本地开发与服务器部署说明](本地开发与服务器部署说明.md)。
