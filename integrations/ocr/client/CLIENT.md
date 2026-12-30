# 新版 OCR 的两个客户端

基线是 [alibaba/open-code-review 的 e4d87a0e](https://github.com/alibaba/open-code-review/commit/e4d87a0e40fe40fe2eb636997ea238ca68c2fadc)，对应 `v1.15.4-8-ge4d87a0e`。R18 新版原生对照与 R22 方案一沿用这次提交的分组、评审循环、提示和工具定义。R22 只跑了两个 ZG 后端。

| 评审组 | 程序 | 检索路径 |
|---|---|---|
| 新版 OCR 原生 | `ocr-native` | 上游 `git grep` |
| ZG v3 | `ocr-zg` | 本机网关调用 ZG v3 的 MCP 检索 |
| R22 方案一 | 同一个 `ocr-zg` | 本机网关调用独立的 ZG 组件并组合回执 |

后端由启动客户端的网关决定。两组 ZG 保持同一份二进制，不要使用 R18 的 `ocr-combo` 提示或另加旧版规划补丁。

## 从仓库根目录构建

需要 Git、Python 3.10 以上、Go 1.26.10 及可用的 Go 模块缓存或下载源。脚本只从指定的本地 Git 仓库复制源码，另建临时检出，固定 commit 后构建两次。输出目录须在 OCR 源码树之外且为空，临时编译和测试文件放在输出目录下。

```sh
set -eu
work="$PWD/.cache/ocr-clients"
mkdir -p "$work"
git clone https://github.com/alibaba/open-code-review.git "$work/upstream"
python3 -B integrations/ocr/client/build.py --source "$work/upstream" --out "$work/bin"
```

已有包含该提交的完整本地仓库时，直接替换 `--source` 路径并省略 clone。已有依赖缓存时可在 Python 命令前设置 `GOPROXY=off`。构建不会启动评审或访问模型。

[构建脚本](build.py) 先对原生检出运行工具、配置、模板和规划测试，编译 `ocr-native`。随后只应用一次 [R18 网关补丁](r18-gateway.patch)，通过 `TestZG` 系列测试后带 `-X github.com/alibaba/open-code-review/internal/tool.zgEnabled=1` 编译 `ocr-zg`。省略这个链接参数会继续走原生搜索，脚本会检查链接结果。两次编译均关闭 CGO，检查模块完整性、源码版本、修改状态和工具定义。

[历史构建记录](frozen.json) 保存基线、Go 工具链、补丁、链接参数和 SHA-256。脚本在产物目录生成 `manifest.json`、`native.json`、`zg.json` 和两个可执行文件。原环境为 macOS arm64。若工具链和平台相同，应复核 `matches_frozen_binaries` 为 `true`。其他平台的二进制摘要通常不同，仍须检查工具定义、回环请求和新旧版本侧回执。两份工具 JSON 是运行时追加比较侧说明前的静态定义。

## 运行约定

原生客户端无需网关。增强客户端由适配层在子进程环境中设置 `OCR_ZG_URL=http://127.0.0.1:<port>/code_search` 和本次随机生成的非空 `OCR_ZG_TOKEN`。每个评审进程独立绑定本次 PR 的 head 和 merge-base，避免不同后端共享令牌、工作目录或可写索引。

客户端先执行上游搜索词校验和路径规范化，再通过带 Bearer 认证的 HTTP POST 发送 `side`、`revision`、`query`、`file_patterns`、`case_sensitive`、`regex`、`max_matches`。版本侧为 `new` 或 `old`，上限 100，检索调用沿用 10 秒超时。成功响应要求 HTTP 200 和带非空 `text` 的 JSON，客户端读取上限 1 MiB。旧侧版本头由 OCR 添加。网关未配置、版本不符或请求失败时应记录错误，禁止回退到 Git。

[返回交接页](../HANDOFF.md)
