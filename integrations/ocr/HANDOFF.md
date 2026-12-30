# OCR 方案一交接 · R22

当前分支保存 **R22 的方案一**。模型继续使用 OCR 的 `code_search`。适配层把一次查询拆为 ZG 的文本搜索、定义、图谱入边和作用域查询，组合为一份回执。后续工作是把这些能力移到上游主线可维护的接口，同时保持检索行为和模型所见正文。

- 先看 [R18、R20、R22 结果及逐 PR 计数](results/RESULTS.md)。R22 同轮 148 条 PR 上，方案一 F1 **35.04**，原版 ZG v3 **34.48**。差值 +0.56 分，按仓库配对重采样的 95% 区间为 [−1.17, +2.73]。
- 新版原生只在 R18 跑过。跨轮共同判分的 147 条 PR 上，R18 原生 **35.01**，R22 方案一 **35.06**。分组与采样会变化，现有数据不足以确认稳定提升。
- 接手开发请先运行下面的离线测试，再读[接口迁移清单](PORTING.md)。原版 v3 留作独立对照。后续改动建议从当前提交另开分支，保留可回放的基线。

## 三条链路和版本

| 组别 | 入口 | 执行路径 |
|---|---|---|
| 新版 OCR 原生 | 干净的 `ocr-native` | 上游 `git grep` |
| ZG v3 原版 | `ocr-zg` 加 `--backend v3` | [本机网关](adapter/gateway.py) → MCP `zvec_grep_code_search` → [v3 实现](../../rust/crates/zg-transport-mcp/src/code_search.rs) |
| 方案一 | 同一份 `ocr-zg` 加 `--backend aligned` | [组合逻辑](adapter/compose.py) → [常驻进程](adapter/components.py) → [四项 Rust 命令](../../rust/crates/zg-transport-mcp/src/r14_components.rs) |

1. 评审端固定 [alibaba/open-code-review e4d87a0e](https://github.com/alibaba/open-code-review/commit/e4d87a0e40fe40fe2eb636997ea238ca68c2fadc)。[客户端补丁与构建](client/CLIENT.md)只切换检索后端。R22 使用原生工具列表、参数、描述、系统提示和评审循环。R18 的 `combo` 是早期方案一。
2. ZG 从 [egolearner/zvec-grep 的 v3 提交 1b3d9c7](https://github.com/egolearner/zvec-grep/commit/1b3d9c736649c5316a3e1d52751fb80b455a5a70) 起步。`1846f60` 固化两个后端共用的纯全文及图谱建库补丁，`7ff7e3a` 增加按特性编译的组件进程。这里的“原版”指 v3 的检索逻辑。两组都跳过向量计算和存储。组件文件沿用最初的 R14 文件名，R22 关闭额外关系类型标签及短续文。
3. 迁移参照是 [zvec-ai/zvec-grep main 的 88dc3af](https://github.com/zvec-ai/zvec-grep/commit/88dc3af091b3691e55cd18def068c5a224583839)。该主线尚未完成接口补齐和回执对齐。不能仅取本分支顶部两个 Rust 提交就假定具备全部 v3 能力。

## 从零检查，不请求模型

在分支根目录使用 Python 3.11 以上、Git、macOS 或 Linux。编译按[原生构建指南](../../rust/docs/development/building.md)准备 Rust 1.98.0、编译工具和运行库。下列命令使用 Cargo 默认输出目录。首次拉取依赖可能需要联网。

```sh
set -eu
umask 077
mkdir -p "$PWD/.cache/ocr-tmp"
export TMPDIR="$PWD/.cache/ocr-tmp" TEMP="$PWD/.cache/ocr-tmp" TMP="$PWD/.cache/ocr-tmp"
python3 -B integrations/ocr/results/verify.py
python3 -B -m unittest discover -s integrations/ocr/adapter
(
  cd rust
  cargo build --locked --release -p zg-cli --bin zg --features zg-engine/fts-only
  cargo build --locked --release -p zg-cli --bin zg-components --features ocr-components
  cargo test --locked --release -p zg-engine --features fts-only --lib fts_only_
  cargo test --locked --release -p zg-transport-mcp --features ocr-components --lib code_search::tests
)
python3 -B integrations/ocr/smoke.py --zg rust/target/release/zg \
  --worker rust/target/release/zg-components
```

[smoke.py](smoke.py) 自动创建两次提交的 Go 示例仓库，为每个后端分别建新旧两个索引，启动本机回环服务。检查每份回执都有匹配行、定义、入边及作用域，同一侧两个后端正文摘要相同，两个版本的正文摘要不同。成功末行以 `OK: text, definition` 开头。测试无需 OCR、API 密钥、评测数据或历史缓存。

## 接入真实 PR

1. [构建两份 OCR 客户端](client/CLIENT.md)，用 [frozen.json](client/frozen.json) 检查代码、补丁、工具和二进制摘要。
2. [准备源码、建库、探针与评审命令](adapter/ADAPTER.md)。`new` 绑定 PR head，`old` 绑定 merge-base。OCR 的 `--from` 仍传 PR base。各后端和版本侧独立使用可写目录、索引、HOME 和进程。
3. [snapshots.json](snapshots.json) 有 148 条 PR 的 URL、base、head、merge-base、Git tree、FTS 过滤器、排除路径摘要和分组摘要。[prepare_pair.py](prepare_pair.py) 用本地 Git 对象核对内容并从路径摘要恢复排除项。共 296 个快照，其中 76 个有排除项。保留源仓库及其 Git 对象，检出副本会引用它们。索引命令中的 `--embedding` 沿用历史配置，是否跳过向量以构建特性和 `schema.fts_only` 为准。
4. 只查看[历史结果](results/RESULTS.md)无需私有文件。复跑固定分组时，仅需将交接人提供的分组配置原样保存为仓库根目录下的 `.cache/ocr-r22/frozen.json`（与公开的 `client/frozen.json` 构建记录不同）。不要提交此文件或运行结果。

## 三组复测

从仓库根目录执行，需要 Go 1.26.10 及支持 `GIT_ATTR_SOURCE` 的 Git。本机验证使用 Git 2.54。脚本获取固定版 OCR、公开 AACR v2.1 参考和[官方源码快照](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench-repos)，校验后按需重建全文和图索引。

```sh
B=integrations/ocr/bench
python3 -B "$B/build.py"
python3 -B "$B/fetch.py" --case gofr-dev__gofr@49ab394
python3 -B "$B/run.py" smoke
```

`smoke` 使用本地模拟回复验证三条检索链路，不产生新评分。全量执行前通过环境变量设置 `DASHSCOPE_API_KEY`，专属工作空间另设 `DASHSCOPE_BASE_URL`。下方 `live` 会向 DashScope 发送评审和判分材料并产生费用。请在获授权的环境执行。

```sh
python3 -B "$B/fetch.py" --all
python3 -B "$B/run.py" check
python3 -B "$B/run.py" live --all --jobs 3
```

默认同批运行 `native`、`v3`、`aligned`。重复同一命令可复用完成的评审和判分。查看 `.cache/ocr-r22/run-live/summary.json` 的 `common`。原 R22 只包含两个增强组，此处原生也使用同一份固定分组。

## 已验证的范围

- 在 macOS arm64 重新编译了两份 OCR 客户端，二进制 SHA-256 与历史记录一致。Rust 的 2 项建库测试、3 项搜索测试、Python 的 12 项适配测试和上述双后端测试通过。新增 Rust 文件通过 rustfmt。工作区 `cargo fmt --all --check` 仍有原 v3 基线已有的格式差异。
- 对全部 296 个快照复核合并基点、历史 tree 记录及排除路径。用新建的 GoFr #1617 双侧索引回放 11 次，方案一正文全部匹配。其他 147 条未逐条从零建库。
- 在独立恢复的历史索引上，两后端分别回放同一批 291 次方案一查询，来自 GoFr #1617、Checkmate #2883、Ollama #9746 和 #9379、Kestra #7381、OpenCV #27284。每个后端均有 290 份网关正文逐字节匹配及 1 份相同错误。此项核对在 OCR 添加旧侧版本头之前进行，未覆盖全部历史请求或并发超时。
- [结果复算](results/verify.py) 使用已判分计数。交接时未重新发起模型评审或判分。后续三组测试应固定同一批分组、顺序及任务时间，独立执行每组主审，分别报告正文一致性、失败率、耗时和配对 F1。
