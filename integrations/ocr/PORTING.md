# 接口调整与功能补齐清单

[回到交接页](HANDOFF.md) · [运行与探针](adapter/ADAPTER.md) · [历史结果](results/RESULTS.md)

对照 [zvec-ai/zvec-grep main 88dc3af](https://github.com/zvec-ai/zvec-grep/commit/88dc3af091b3691e55cd18def068c5a224583839)。目标是让上游提供足够的结构化结果，由 OCR 适配层复用现有组合逻辑。**优先保持行为。** 只有能拿到完整输入并验证结果一致的步骤才移到适配层。所有已用到的能力都需保留，包括低频关系和零命中时的建议。

## 现有接口

[OCR 客户端](client/r18-gateway.patch) 校验原参数后发一次本机请求。网关检查令牌、`side`、`revision`、路径和上限。[组合器](adapter/compose.py) 在同一版本的 [worker](../../rust/crates/zg-transport-mcp/src/r14_components.rs) 上顺序执行操作。worker 的首个参数固定源码根，stdin 和 stdout 每行一个 JSON，输入含 `op`。这是内部协议，worker 当前复用 [v3 的私有格式化函数](../../rust/crates/zg-transport-mcp/src/code_search.rs)。四个命令没有作为新工具暴露给模型。

| 操作 | 请求字段 | 结果字段及用途 |
|---|---|---|
| `rg` | `query, file_patterns, regex, case_sensitive, limit` | `files` 按相对路径给出路径优先级、大小写精确标志、行号及正文。`symbol` 用于触发定义查询。`missing` 控制能否放宽路径 |
| `find_definition` | `symbol, file_patterns, file_count, wide` | `header, boost, callable, suggestions` 提供定义区块、加权文件、入边触发标志和近似建议 |
| `incoming` | `symbol, file_patterns` | `header, boost, kinds` 提供关系区块、加权文件和记录用的类型。保持现有标题，类型不额外写进模型正文 |
| `enclosing` | `rows` 为路径和一组行号的数组 | `labels` 为路径、行号、限定名三元组的数组。仅查询最终选定的前 30 个文件，连续相同标签合并 |

独立操作与独立模型工具是两件事。建议先保留常驻 Rust 进程，以结构化引擎 API 实现这四项。只有改为进程外的通用 daemon 时才需要扩展[服务协议](https://github.com/zvec-ai/zvec-grep/blob/88dc3af091b3691e55cd18def068c5a224583839/rust/crates/zg-daemon-protocol/src/lib.rs)。目前两个版本各有一条独立管道，同一次查询的排队和执行共享 9 秒，OCR 侧上限 10 秒。主搜索错误要上报，可选组件返回空值时按原逻辑降级并记日志，超时不能悄悄切回 Git。

## 上游已有能力和需要补齐的部分

| 能力 | upstream main 可复用的实现 | 保持 R22 行为的要求 |
|---|---|---|
| 文本匹配 | [context](https://github.com/zvec-ai/zvec-grep/blob/88dc3af091b3691e55cd18def068c5a224583839/rust/crates/zg-engine/src/api/context.rs) 支持 `rg=true`、固定串、正则、大小写、glob 和上限 | 复用结构化结果。适配层可做路径转换、精确大小写标记、符号提取与配额。普通请求最多 600 个候选。仅在所有正向字面路径都不存在且没有正向 glob 时允许放宽路径，真实文件零匹配不可越界 |
| 定义和建议 | [definitions](https://github.com/zvec-ai/zvec-grep/blob/88dc3af091b3691e55cd18def068c5a224583839/rust/crates/zg-engine/src/api/definitions.rs) 已有精确名、限定名、签名和短正文 | 补 `symbol_kind`、`suggestions`、错误作用域的裸名建议、保持原大小写的 FTS 近似建议和模块路径回退。截断前按生产路径优先，再按类别及路径选择，显式指定非生产目录时关闭生产优先。常规取 12 项，放宽取 6 项。按现有歧义规则筛选后最多显示两个定义，近似建议最多五条 |
| 通用入边 | [relationships](https://github.com/zvec-ai/zvec-grep/blob/88dc3af091b3691e55cd18def068c5a224583839/rust/crates/zg-engine/src/api/relationships.rs) 支持 `Direction::In` 且 `kinds=None` | 使用全部入边。现有 `callers` 只取 Calls，保持其原语义。路径约束筛选根定义，关系来源可跨目录。补模块路径兜底、同快照实体的 `RelationshipEdge.snippet` 和截断前排序。生产优先时每个定义先看 20 条再取 5 条，最终前两个定义合计展示至多 5 条 |
| 作用域 | [读视图](https://github.com/zvec-ai/zvec-grep/blob/88dc3af091b3691e55cd18def068c5a224583839/rust/crates/zg-engine/src/storage/store/read_view.rs) 可按文件访问实体 | 补批量 `enclosing_symbols`。取覆盖指定行的最窄有效实体，区间同宽时优先函数，跳过符号自身的起始行，返回限定名 |
| 纯全文和图索引 | 已有图谱与 FTS 查询。[上游存储](https://github.com/zvec-ai/zvec-grep/blob/88dc3af091b3691e55cd18def068c5a224583839/rust/crates/zg-engine/src/storage/store/mod.rs) 的 schema 已有变化 | 移植 `1846f60` 的无向量建库和模式校验。保留全文、符号和图，跳过 embedding 计算及向量字段。旧补丁在该主线有文件冲突，旧缓存也不能直接交给主线打开。为主线单独建库，保留原基线快照 |

**不要在候选被截断后才修正顺序。** 已被丢弃的定义、关系和片段无法靠最终重排找回。适配层可以负责触发、候选展示筛选、文件加权、每文件配额、总字节预算、截断提示、去重、空结果和排版。路径优先级与非生产目录判定必须和引擎保持一致。

## 为什么保留这些能力

R22 方案一共 4,541 次 OCR 搜索，其中 1 次未通过客户端参数校验，4,540 次到达网关，4,487 次返回正常正文。下表按请求去重，多个区块可共存。新增位置相对同一份回执的普通命中计算，入边再扣除定义区块。出现新增证据不能单独证明 F1 增益。

| 能力 | 触发请求 | 展示回执 | 涉及 PR | 观察 |
|---|---:|---:|---:|---|
| 文本命中 | 4,540 | 3,744 | 148 | 900 次只有普通结果 |
| 作用域 | 3,744 | 2,631 | 148 | 1,910 次是普通结果之外唯一增强 |
| 定义 | 2,858 | 969 | 138 | 846 份多出源码行 |
| 入边 | 783 | 605 | 120 | 131 份多出位置，覆盖 61 条 PR |
| 近似建议 | 随定义查询 | 36 | 21 | 7 份的新增位置在同一遍评审后来被读取 |

- 关系回执中出现 Calls 439 次、Contains 261 次、Imports 25 次、Extends 7 次、Implements 2 次，类型可共存。只保留 Calls 会丢失已有信息，例如 OpenCV #27284 的跨目录继承实现。另有 74 份回执因请求的字面路径不存在获得补充，35 份展示定义，39 份展示更宽范围的文本命中。
- 605 份关系回执中 588 份有现场源码。尝试由适配层按 Git 行号补齐后，仅 570 份的现场源码和缺失状态完全一致。定义正文中只有 462 / 950 个区块的展示行全部一致。实体边界、截断和无片段状态都会影响结果，继续用 ZG 的实体片段。

## 验收顺序

1. 先跑[离线测试](HANDOFF.md)。增加边界用例，覆盖生产与测试目录重名、错误限定名、限定文件无匹配、失效路径、非 Calls 关系、作用域重叠和截断位置。
2. 有授权的历史数据时，按同侧、同提交、同范围、同参数逐条回放，分开核对候选、顺序、片段、作用域、最终正文和错误。具体命令见[私有日志回放](adapter/ADAPTER.md#私有日志回放)。目标覆盖 4,487 份正常回执及单独的失败清单，另检验 OCR 添加的旧侧版本头。串行回放无法证明并发下的超时等价。
3. 最后在同一批 PR 和分组上做新版原生、原版 v3、迁移后方案一三组对照。沿用 [R22 的 medium 配置和计分口径](results/RESULTS.md)。给出同样本 F1、覆盖、失败、检索次数和 token。保留独立检索回放结果，以便区分路径波动与实现变化。
