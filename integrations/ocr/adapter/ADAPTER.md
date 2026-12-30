# 在新版 OCR 上切换 ZG v3 和 R22 方案一

两个增强组共用[同一份 OCR 客户端](../client/CLIENT.md)和原生 `code_search` 定义。网关只监听本机随机端口，按版本侧选取绑定的源码和索引。

| 启动参数 | 网关执行路径 |
|---|---|
| `--backend v3` | [gateway.py](gateway.py) 启动两套私有 MCP 服务，直接调用原版 `zvec_grep_code_search` |
| `--backend aligned` | [components.py](components.py) 按版本侧维护常驻 `zg-components`，由 [compose.py](compose.py) 依次选择 `rg`、`find_definition`、`incoming`、`enclosing` |

方案一保持 R22 的排序、截断、范围回退和关系标题。类型仅进私有日志，不在正文加标签或续文。每侧一条组件管道，排队和执行共享 9 秒，OCR 客户端上限 10 秒。主要检索失败会报错。可选查询返回空值时保留原文并在日志记录 `failed`。组件超时返回 504，不会切换到 Git。

## 准备测试

从仓库根目录执行，需要 Python 3.11 以上、Git、POSIX 文件锁和本机回环通信。Python 只使用标准库。先构建同一提交的 FTS-only 版 `zg` 和 `zg-components`，确保各自能加载匹配的动态库。设置 `REPO` 为完整本地被评审仓库的绝对路径，`HEAD_SHA` 和 `BASE_SHA` 为 PR 的完整提交号。以下命令在仓库外的被评审源码上工作，私有结果写入本仓库的 `.cache`。

```sh
set -eu
umask 077
ZG="$PWD/rust/target/release/zg"
WORKER="$PWD/rust/target/release/zg-components"
ADAPTER="$PWD/integrations/ocr/adapter"
MERGE_BASE=$(git -C "$REPO" merge-base "$BASE_SHA" "$HEAD_SHA")
mkdir -p "$PWD/.cache"
WORK=$(mktemp -d "$PWD/.cache/ocr-run.XXXXXXXX")
export TMPDIR="$WORK" TMP="$WORK" TEMP="$WORK"
python3 -B -m unittest discover -s "$ADAPTER"

for backend in v3 aligned; do
  PAIR="$WORK/$backend"
  python3 -B integrations/ocr/prepare_pair.py --repo "$REPO" --pair "$PAIR" \
    --head "$HEAD_SHA" --merge-base "$MERGE_BASE" --zg "$ZG"
done
```

如果已独立恢复快照，可跳过建库。每个 `PAIR` 都有 `new/{source,home,store}` 和 `old/{source,home,store}`，分别对应 head 和 merge-base。源码为干净检出，`home/.zvec-grep/config.json` 只绑定本侧的源码绝对路径和 store。`store/manifest.json` 的路径、图索引设置和 `index/schema.json` 的 FTS 模式要一致。不要移动已绑定的工作区或共享两组的可写目录。启动器校验路径、HEAD 和存储配置，无法仅凭路径证明归档的原始 Git tree，外部恢复时需另核对归档摘要和版本。

## 本机检索对照

将 `QUERY` 改成测试仓库中已知的符号。探针会在两侧各查询一次，不联系模型。可追加 `--pattern src/`、`--regex` 或 `--case-sensitive`。`probe.py` 输出每侧网关正文的字节数和 SHA-256，旧侧版本头稍后由 OCR 添加。

```sh
QUERY=runAction
for backend in v3 aligned; do
  python3 -B "$ADAPTER/run.py" --backend "$backend" --case "$HEAD_SHA" \
    --zg "$ZG" --worker "$WORKER" --pair "$WORK/$backend" \
    --head "$HEAD_SHA" --merge-base "$MERGE_BASE" --log "$WORK/$backend.probe.jsonl" \
    -- python3 -B "$ADAPTER/probe.py" --head "$HEAD_SHA" --merge-base "$MERGE_BASE" \
    --query "$QUERY" > "$WORK/$backend.digest.json"
done
diff -u "$WORK/v3.digest.json" "$WORK/aligned.digest.json"
```

比较时也要核对两份日志的 `hit`、`files`、`definition`、`callers`、`enclosing`，避免把两次空命中当作增强能力验证。日志每次须用新文件。希望锁定构建产物时，在分隔符 `--` 前加 `--build-manifest PATH`。该 JSON 的 `original` 和 `worker` 字段分别是两个程序的 SHA-256，`libraries` 为同目录下动态库文件名到 SHA-256 的映射。省略时网关记录实际程序摘要。

## 启动评审

[run.py](run.py) 将临时 `OCR_ZG_URL` 和 `OCR_ZG_TOKEN` 交给 `--` 之后的受信子进程，退出后关闭服务。运行前配置独立的 OCR 工作环境和模型凭据。下面会请求模型，执行单条 PR 的方案一评审。先为正式实验准备新的快照副本，避免探针对缓存温度的影响。将 `backend` 改为 `v3` 并使用对应独立目录即可运行对照。

```sh
backend=aligned
OCR="$PWD/.cache/ocr-clients/bin/ocr-zg"
PAIR="$WORK/$backend"
python3 -B "$ADAPTER/run.py" --backend "$backend" --case "$HEAD_SHA" \
  --zg "$ZG" --worker "$WORKER" --pair "$PAIR" \
  --head "$HEAD_SHA" --merge-base "$MERGE_BASE" --log "$WORK/$backend.review.jsonl" \
  -- "$OCR" review --repo "$PAIR/new/source" --from "$BASE_SHA" --to "$HEAD_SHA" \
  --format json --audience agent --effort medium --concurrency 8 --timeout 30 --max-tools 50 \
  > "$WORK/$backend.review.json"
```

原生组直接用 `ocr-native review` 和相同参数，在独立源码目录运行。历史 R22 固定了评审分组和时间，直接运行客户端会重新分组。本页命令用于检索和单次接入验证，未包含历史分组回放、模型代理或 AACR 判分。

私有 JSONL 含查询词、文件路径和回执摘要，评审输出也可能含源码。不要提交这些文件，不要把子进程环境写入日志。

## 私有日志回放

已有同一 PR 的 R22 网关日志时，把 `HISTORY` 指向该 PR 的原始 `search-calls.jsonl`，从上面的准备步骤取得 `WORK` 等变量。两个后端读取同一个输入，各输出新的私有日志。无需模型请求。

```sh
for backend in v3 aligned; do
  python3 -B "$ADAPTER/run.py" --backend "$backend" --case "$HEAD_SHA" \
    --zg "$ZG" --worker "$WORKER" --pair "$WORK/$backend" \
    --head "$HEAD_SHA" --merge-base "$MERGE_BASE" --log "$WORK/$backend.replay.jsonl" \
    -- python3 -B "$ADAPTER/replay.py" "$HISTORY"
done
```

[replay.py](replay.py) 逐行发送原始的七个请求字段，比较网关正文的 SHA-256。错误按 HTTP 状态与错误文本比较。输出统计及有差异的输入行号，发现差异或输入为空时以非零状态退出。该检查不包含 OCR 添加的旧侧版本头，也不能还原多组并发造成的排队时间。原始日志未随分支分发。

[返回交接页](../HANDOFF.md)
