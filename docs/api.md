# 接口参考

[English](en/api.md) · 中文

程序使用 CueMem 的各种方式：Python SDK（`Memory`、`AsyncMemory`）、远程客户端（`MemoryClient`、`AsyncMemoryClient`）、`cuemem serve` 的 HTTP 接口（`/api` 与 Mem0 形状的 `/api/v1`）、OpenAI 兼容的记忆代理（`/v1`）、MCP Server（stdio 与 HTTP）、环境变量与可选依赖。签名以 CueMem 0.10.0 为准（`src/cuemem/sdk.py`、`client.py`、`api/`）。背后的决定见[决策记录](decisions.md)：D-061（SDK）、D-062（记忆代理）、D-063（导出）、D-056（部署与令牌）、D-069（第二轮体检，`/api/v1` 的大部分、`MemoryClient`、限定作用域的令牌、metadata、`update` 与 `reset` 都是这一轮加的）、D-070（第三轮体检，加了 `status`、HTTP 上的 MCP、请求的大小上限、闲置结束、带类型的客户端与下面 Mem0 的写法）、D-071（仓库公开之后的第四轮体检：按令牌的上限、Qdrant 的 API Key、公网监听更严的检查、请求头里不是 ASCII 的 ID、跨过重启的 run）、D-072（第五轮体检：`wait` 的上限、传输出错的代码、`valid_at` 按时间段、`cuemem reindex`）、D-073（第六轮体检：`context`、幂等的 `add`、`cuemem keys` 与令牌文件的热加载、每个令牌同时处理的请求有上限）、D-074（第七轮体检：`delete_many` 与 `delete_all` 的预演、各处同样的 `at` 写法、浏览接口的 `show_expired`、可选的过期之后真的删掉、一个数据库一个进程、进行中的会话与留着重试的写回有上限）、D-075（第八轮体检：停放的代理会话、打开文件数上限之前的余量与 `max_spaces`、边读边写的导出、就绪检查与向量库的错误码、一条一行的日志、`cuemem --version` 与升级、事实条目的 `negated` 与 `cardinality`、导入 Mem0）、D-076（第九轮体检：经记忆代理的工具调用后续请求也带这一轮的记忆、转发的补全记进用量账本、`/v1/responses` 收下更多参数并支持文字的流式、`/mcp` 只认 POST 并带工具的提示、固定版本的 `/docs` 页面、导出是开始那一刻的内容、`MemoryClient` 的 `max_retries`、被截断的抽取对半分开、导入时成批向量化）、D-077（第十轮体检：ID 最多 256 个字符、按令牌的每日 token 预算、以系统消息结尾的请求算新的一轮、带哈希的会话名、代理的 trace 行与探活里的计数、可选的 `/metrics`、`context(max_chars=)`、Claude Code 的钩子、`cuemem import` 经服务导入与导入 ChatGPT、Claude 的导出、`consolidation.language`、更多的中文时间表达，以及[配置参考](configuration.md)）。

语言：SDK 的返回值与它自己的报错、`/api/v1`、记忆代理与 MCP 工具是英文；命令行、较早的 `/api` 接口、401 的说明，以及核心模块更深处抛出的报错（缺 Key、向量库被占用、配置写错）是中文。

## 安装

| 需要什么 | 安装 |
|---|---|
| SDK、命令行、HTTP 接口、记忆代理、MCP | `pip install "cuemem @ git+https://github.com/FlickYan/cuemem"` |
| + 本机向量，不要 Key（fastembed；`deepseek` 预设要用） | 可选依赖 `local` |
| + `cuemem serve` 的浏览器界面（Gradio） | 可选依赖 `ui` |
| + 评测的图，以及控制器与门控的训练脚本（matplotlib、scikit-learn） | 可选依赖 `eval` |
| + 框架集成 | 可选依赖 `openai-agents`、`langgraph`、`anthropic`，三个都要时 `integrations` |

可选依赖可以叠加：`pip install "cuemem[ui,local] @ git+https://github.com/FlickYan/cuemem"`。CueMem 还没有发布到 PyPI，PyPI 上名叫 cuemem 的包不是这个项目：一律从 GitHub 安装。需要 Python 3.12 或更新的版本。源码仓库里 `uv sync` 经开发依赖组装上 `ui` 与 `eval`；`uv sync --no-dev` 时要加 `--extra ui --extra eval`。

- 没装 `ui` 时，`cuemem serve` 只提供 `/api`、`/api/v1`、`/mcp`、`/docs` 与 `/v1`，并说明怎么装界面（`pip install "cuemem[ui] @ git+https://github.com/FlickYan/cuemem"`，源码仓库里是 `uv sync --extra ui`）。
- 没装 `eval` 时，`cuemem eval run`（`--build-only` 除外）与 `cuemem eval report` 给出同样的安装提示、退出码 1；`eval split`、`eval probe`、`eval audit` 与 `data download` 照常。
- Docker 镜像缺省装 `ui` 与 `local`；`docker build --build-arg EXTRAS= .` 构建只有接口的镜像。镜像里缺可选依赖时办法是重新构建，例如 `docker build --build-arg EXTRAS="--extra ui --extra local" -t cuemem .`（再加 `--extra eval` 等），镜像里的提示也这样说：容器里的 pip 装进别的环境，镜像里也没有 git。
- 用 pip 装的依赖里有 `cuemem[ui]` 时 Pillow 仍解到 13 以下：gradio 声明了 `pillow<13`（只装 `cuemem[local]` 时解到 fastembed 0.9.1，它允许 Pillow 13），而 Pillow 12 有只在 13 修好的安全公告。接收别人图片的服务请用 Docker 镜像，或在源码仓库里 `uv sync --locked`，它们装的是 Pillow 13。两者发给模型的图片字节相同。
- `local` 在 Apple Silicon 上要 macOS 14 或更新（onnxruntime 1.24 起只有 macOS 14 arm64 的 wheel）。Intel Mac 上锁文件给 `local` 装 onnxruntime 1.23.2（Python 3.12 与 3.13；那里不支持 Python 3.14），`uv sync` 要从源码构建 cryptography（需要 Rust 工具链）；用 Docker 镜像可以避开这两点。
- 包带着 `py.typed`，mypy 与 pyright 会检查对 CueMem 的调用（升级之后可能报出新的、正确的错误）。

## 记忆空间与身份

`user_id` 与 `agent_id` 合起来定一个记忆空间，各空间互不相通：

| 参数 | 空间 |
|---|---|
| `user_id="alice"` | `alice` |
| `agent_id="shop"` | `agent/shop`（这个 Agent 自己的记忆） |
| `user_id="alice", agent_id="shop"` | `shop/alice`（Agent shop 记得的关于 alice 的事） |

- ID 里的 "/" 与 "%" 先做百分号转义，所以 `user_id="agent/x"` 与 `agent_id="x"` 不会落进同一个空间。两个 ID 至少给一个（否则 ValueError）。`cuemem.sdk.space_for(user_id, agent_id)` 算出空间，`space_owner(space)` 是它的逆。
- **ID 最多 256 个字符**（`cuemem.sdk.MAX_ID_CHARS`，D-077），并且必须是合法的 Unicode 文字。更长的 `user_id`、`agent_id` 在每个方法上（读与删也算）都抛 ValueError（`user_id must be at most 256 characters (got N).`，不回显 ID），在 `/api/v1`、`/mcp` 与记忆代理上是 HTTP 400；有落单代理项的 ID（例如 JSON 里的 `\ud83d`）也一样（`user_id must be a string of well-formed Unicode text (it has an unpaired surrogate).`）。`run_id` 的长度上限相同，但只在 `add` 与 `open_run` 上查，所以有这个上限之前写下的更长的 run 照样能检索、结束与遗忘。256 个字符放得下电子邮件地址（254）与 UUID；直接拿 JWT 当用户 ID 的部署要换成短一些的 ID。已经存下的东西不改写：不超过 256 个字符的 ID 算出的空间与以前相同，以前用更长的 ID 建的空间仍可以由管理令牌在 `/api` 上、或用命令行（`--space`）按空间 ID 访问；限定作用域的令牌在 `/api` 上点名这样的空间时得到 400。限定作用域的令牌不能导入会话 ID 超过 256 个字符的文件（`POST /api/spaces/import` 与 `POST /api/v1/import` 回 400；管理令牌、SDK 与命令行的导入不查，旧的导出照样能恢复），令牌文件里写着超过 256 个字符的 ID 或前缀时加载失败。
- `run_id` 是空间里的一个会话（一段对话）。不给时每次 `add` 自成一个会话。
- 记忆 ID（事实、对话片段或图片的 `id`）本身属于某一个空间，所以 `get`、`history`、`update`、`delete` 与 `media` 只要 ID。

## Python SDK：`Memory`

```python
from cuemem import Memory

# Memory() 用默认配置，Memory(preset="ollama") 用本机模型
m = Memory(preset="openai")
m.add("I moved to Munich last month.", user_id="alice", wait=True)
m.search("Where do I live now?", user_id="alice")
m.close()  # 或者：with Memory() as m: ...
```

`Memory` 线程安全。方法返回普通的字典与列表，形状照 Mem0。

### 构造

```python
Memory(
    config: Mapping[str, Any] | Settings | None = None,
    *,
    preset: str | None = None,
    home: str | Path | None = None,
    instructions: str | None = None,
    language: str | None = None,
    background: bool = True,
    peak_policy: Literal["wait", "warn", "allow"] | None = None,
    http_client: httpx2.Client | None = None,
)
Memory.from_config(config: Mapping[str, Any], **kwargs) -> Memory
Memory.from_system(system: MemorySystem) -> Memory
```

| 参数 | 含义 |
|---|---|
| `config` | 嵌套的字典，与默认配置及预设深度合并，例如 `{"roles": {"reader": {"model": "qwen3.8-flash"}}}`（字段见 `src/cuemem/configs/default.yaml`，每个字段与缺省值见[配置参考](configuration.md)）；也可以是 `Settings` 对象 |
| `preset` | `openai`、`ollama`、`deepseek`、`qwen`，或预设 YAML 的路径（不填时看环境变量 `CUEMEM_PRESET`）；给自己的 OpenAI 兼容网关写预设的做法见[配置参考](configuration.md) |
| `home` | 数据目录（默认 `CUEMEM_HOME`；源码仓库里是仓库根目录，否则 `~/.cuemem`） |
| `instructions` | 给抽取的补充说明：记什么、不记什么（Mem0 的 `custom_instructions`） |
| `language` | 记忆（陈述、描述、摘要）用什么语言写（D-077）：`None`（缺省）是内置规则（按汉字比例写成中文或英文），`"auto"` 让抽取模型跟用户的语言，别的值原样当作语言名（`"Japanese"`）。主语（`User`）与谓词仍是英文。设了或改了，已有的空间判为过期，要显式 `consolidate()` 重建，与 `instructions` 一样。也可以写在 `config` 的 `consolidation.language` 或环境变量 `CUEMEM_CONSOLIDATION__LANGUAGE` 里。模型是否照做取决于抽取模型，没有实测 |
| `background` | 在后台线程里抽取事实（默认开；`consolidation.background_workers` 个线程，缺省 4，同一空间一次一个） |
| `peak_policy` | 调用落在 DeepSeek 工作日高峰时段时怎么办：`warn`（SDK 的缺省：按高峰价照常调用并记下来）、`wait`（暂停到高峰结束，在 `cuemem.sdk` 日志上记一条警告）、`allow`（照常调用、不提醒） |
| `http_client` | 调用模型与向量供应商用的 httpx2 客户端（测试用它换上假的网络层） |

- **`config` 里不认识的键报 ValueError**：在打开任何东西之前，列出每个带点的键名与最接近的写法。Mem0 格式的配置另有改写提示：`llm` 与 `embedder` 换成 `preset="openai"` 或 `models` / `roles`，`custom_instructions` 换成 `Memory(instructions=...)`，`vector_store` 的 provider 配置换成 `{"vector_store": {"url": "http://host:6333"}}`；`preset`、`home`、`config_path` 与 `env_file` 是关键字参数。以前不认识的键悄悄忽略，跑的是 DeepSeek + 通义的缺省配置。`Settings` 对象、`CUEMEM_*` 环境变量与 YAML 文件照旧宽松。
- `from_config(config)` 就是 `Memory(config)`：CueMem 的配置字典，不是 Mem0 的 `MemoryConfig`。
- `from_system` 包住进程里已经打开的记忆系统（HTTP 服务与记忆代理就这样用）。一个数据库同一时间只能由一个进程打开（锁住 `<数据库>.lock`，本地模式与 Qdrant 服务端都一样），`cuemem serve` 正占着的数据目录再 `Memory()` 会报 `StorageLockedError`，写明拿着锁的进程的 pid 与命令；这时用 `MemoryClient` 连服务（见[一个数据库一个进程](#one-process-per-database)）。同一个进程里对同一个数据目录再开一个 `Memory()` 也被拒绝。

### 方法

| 方法 | 返回 |
|---|---|
| `add(messages, *, user_id=None, agent_id=None, run_id=None, metadata=None, expiration_date=None, timestamp=None, infer=True, wait=False, idempotency_key=None)` | `{"results": [事件], "session_id", "turn_ids", "status", ...}` |
| `search(query, *, user_id=None, agent_id=None, run_id=None, limit=None, mode="auto", at=None, router="learned", lam=None, filters=None, top_k=None, min_level="l1", show_expired=False)` | `{"results", "images", "profile", "level", "see", "reasons"}` |
| `context(query, *, user_id=None, agent_id=None, at=None, mode="auto", router="learned", lam=None, min_level="l1", wrap=True, max_chars=None, exclude_run_id=None)` | `{"context", "level", "reasons", "recalled", "see", "refs", "truncated"}` |
| `answer(question, *, user_id=None, agent_id=None, mode="auto", at=None, router="learned", lam=None)` | `{"answer", "evidence_sufficient", "citations", "level", "reasons"}` |
| `get_all(*, user_id=None, agent_id=None, run_id=None, include_superseded=False, valid_at=None, known_at=None, limit=None, filters=None, top_k=None, show_expired=False)` | `{"results": [事实]}` |
| `get(memory_id)` | 一条事实、对话片段或图片，或 `None` |
| `media(media_id)` | 图片原文件的字节，或 `None` |
| `history(memory_id)` | 一条事实的版本链，从最早到最新，每个版本带 `"event": "ADD"` 或 `"UPDATE"`；别的 ID 是 `[]` |
| `update(memory_id, text=None, *, metadata=None, data=None)` | `{"message", "id", "results", "session_id", "turn_ids", ...}` |
| `delete(memory_id, *, dry_run=False)` | 遗忘报告 |
| `delete_all(*, user_id=None, agent_id=None, run_id=None, dry_run=False)` | 遗忘报告（`dry_run=True` 与 `run_id` 一起时是预演） |
| `delete_many(memory_ids, *, dry_run=False)` | 这些 ID 合起来的遗忘报告，带 `deleted` 与 `missing` |
| `batch_delete(memories)` | 与 `delete_many` 相同，收 `memories=[{"memory_id": ...}]`（Mem0 的写法） |
| `reset()` | `{"message", "spaces_deleted", "turns_deleted", "images_deleted"}` |
| `profile(*, user_id=None, agent_id=None)` | 画像的文字 |
| `status(*, user_id=None, agent_id=None)` | `{"pending", "failed", "background", "errors"}` |
| `open_run(run_id=None, *, user_id=None, agent_id=None)` | run 的 ID |
| `end_run(run_id, *, user_id=None, agent_id=None, wait=False)` | `{"session_id", "turns", "consolidation"}` |
| `run(run_id=None, *, user_id=None, agent_id=None, wait=False)` | 上下文管理器，给出 run 的 ID |
| `close_idle_runs(idle_s, *, now=None)` | 结束的 run 数（只在本地；`cuemem serve` 每分钟调用一次） |
| `consolidate(*, user_id=None, agent_id=None, rebuild=False)` | 巩固报告 |
| `wait(*, user_id=None, agent_id=None, timeout=None)` | `None`：等后台线程把已登记的抽取做完（给了 ID 时只等这个用户或 Agent 的）；`timeout` 秒内没做完时 TimeoutError（抽取在后台照常继续）；`timeout` 是负数时 ValueError |
| `export(*, user_id=None, agent_id=None, derived=True)` | `cuemem.space` 格式的导出（能直接写成 JSON 的字典） |
| `load(data, *, user_id=None, agent_id=None, wait=False, format="cuemem")` | 导入报告（`format="mem0"` 时另有 `skipped`） |
| `spaces()` | 每个空间一个字典：`space_id`、`created_at`、`sessions`、`turns`、`units`、`current_facts`、`facts`、`entities` |
| `close()` | `None`：结束这个对象开着的 run（登记它们的抽取），关闭记忆系统 |

**`add`**。`messages` 是一句话、一条 OpenAI 格式的消息或消息的列表；只存用户与助手的消息。图片放在内容块里（`{"type": "image_url", "image_url": {"url": ...}}`），可以是 data URL 或本地路径；http(s) 的图片地址不下载（ValueError），像素超过 Pillow 的 `Image.MAX_IMAGE_PIXELS`（缺省 89,478,485）的图片以 ValueError "Image too large" 拒绝，什么都不存。发言在线写入，不调用 LLM，立即可检索；事实在后台抽取。

- `run_id`：写进这个会话。每轮 `add` 一次同一个 `run_id` 时，每次都把整段会话重新抽取一遍（还要重放派生记忆）；一段多轮对话用 `with m.run(...)` 包起来，结束时只抽取一次。
- `metadata`：JSON 对象，键是字符串，记在这次写入的每句发言上。它不给抽取模型看，请求不变。由这些发言得来的事实、对话片段与图片都带上它，`filters` 可以按它筛。不是字典时 TypeError；键不是字符串、值写不成 JSON 时 ValueError。
- `expiration_date`：日期、时间或 ISO 字符串；只给日期时到那天结束。过期的记忆不再出现在 `search`、`get_all` 与画像里，除非 `show_expired=True`；`get` 与 `history` 照样取得到，要 `delete` 才删；设了 `CUEMEM_EXPIRED_RETENTION_DAYS` 时除外：`cuemem serve`、`cuemem proxy` 与 `cuemem mcp` 在过期 N 天之后真的删掉这些发言（0：每次清理时删掉所有已经过期的），启动时与之后每天的第一次清理，所以一句发言过期之后最多还要再留大约一天加 N 天。这是一次遗忘：发言以及由它派生的事实、摘要、向量、图片、缓存与 trace 都删掉，每个受影响的空间重放一次（要发巩固的请求，大多由 LLM 缓存给出；重放期间独占这个空间）。只删过期的发言本身：后来引用了它、没有过期时间的回复留着，后来又说过一次、没给过期时间的事实从那一句重新抽出来。已经写出的导出文件不动。只用 SDK 的部署运行 `cuemem forget --expired [--space S] [--older-than-days N]`。同一件事后来又说过一次、没给过期时间，它就不过期。过期的记忆也不出现在 `answer()`、记忆代理注入的 `<memory>`、MCP 与 HTTP 的 recall（`cuemem mcp`、`/mcp`、`/api/spaces/{space}/recall`）、各处的画像（`profile()`、MCP 的 profile 工具、`GET /api/spaces/{space}/profile`、界面的画像栏）、`cuemem serve` 的对话 Agent（它的画像、召回与 `memory_search` 工具），以及 Claude、OpenAI Agents 与 LangGraph 的集成里（召回、自动召回，Claude memory tool 的 `profile.md`、`facts.md` 与 `history/`）。在这些地方，过期的记忆在每一路检索里就排除，不占有效记忆的候选名额（SDK 的 `search` 则是在检索之后过滤，见下）。过期按现在的时钟算，不按提问的时间 `at`。浏览原始数据的事实列表（`GET /api/spaces/{space}/facts`、界面的事实列表）、实体图（`/graph`、界面的实体图）与图库（`/media`、界面的图库）也不给出过期的记忆，除非 `show_expired=true`（界面上是 "Show expired" 复选框）；它们的条目带 `expired`。界面里遗忘用的选择框仍列出过期的条目，好让人删掉它们。`cuemem ask` 不用它们，除非 `--show-expired`。`cuemem inspect facts` 仍列出它们，标 `已过期`（`--hide-expired` 时不列）。`get`、`history` 与导出照旧给出。`GET /api/spaces/{space}/entities` 不列出只有过期的事实提到的实体（作为主语、链接的实体，或名字、别名出现在陈述或宾语里；被取代的事实也算）；`?show_expired=true` 时照旧列出，每行都带 `expired`。没有任何事实提到的实体照样列出（没有可以判断的依据），合并过的描述里仍可能有过期会话的措辞（描述没有按会话的出处）。`cuemem inspect entities` 给这样的实体标 `已过期`（`--hide-expired` 时不列）。
- `timestamp`：这些话是什么时候说的（时间、ISO 字符串或 Unix 时间戳；默认现在）。带时区的时间换算成本机时间。
- `infer=False`：只写日志（`status: "logged"`），之后用 `consolidate()` 抽取。空间里别处的遗忘不会抽取这样的会话，导入它们的导出文件也不会（见导出与导入）；`consolidate()`、`add(wait=True)` 与 `update()` 会，它们巩固的是整个空间。
- `wait=True`：同步抽取，返回 Mem0 风格的事件（`status: "consolidated"`，另有 `consolidation`）。run 还开着时不能用（ValueError：用 `end_run(..., wait=True)` 结束它）。发言存下之后抽取出错（例如模型供应商余额不足）时，`add` 不抛出：返回 `status: "queued"` 与 `error`；发言已经存下，下次巩固时补上抽取，不要再调用一遍。
- 写进去之前出错（向量接口不可用、图片不对）时照常抛出，什么都没存，可以原样重试（经 `MemoryClient` 时只在代码是 `unreachable`、请求根本没到服务端时可以，见下）。发言提交之后不会再抛出：写不进去的 trace（磁盘满、trace 路径不对）只在 `cuemem.core.trace` 日志里记一条警告，下一句的序号与发言写在同一个事务里。
- `idempotency_key`：调用方自己给的键（1–255 个可打印的 ASCII 字符，例如一个 UUID；否则 ValueError），让重发的 add 安全。24 小时内，同一个用户（空间）下同一个键、同一个请求只写一次：重发返回 `status: "duplicate"`、原来的 `session_id` 与 `turn_ids`、`results: []` 与 `replayed: true`；`wait=True`（且 `infer=True`）时先像 `add(wait=True)` 一样等这个用户的抽取做完，这个会话的抽取失败时加上 `error`（还开着的 run 不抽取）。那次写下的发言已经遗忘了时（`delete`、`delete_all(run_id=...)`、任何遗忘），重发返回 `status: "forgotten"`（`session_id` 为 None，`turn_ids` 为 []），什么都不写。同一个键用于不同的请求（`messages`、`user_id`、`agent_id`、`run_id`、`metadata`、`expiration_date`、`timestamp` 或 `infer` 不同；`wait` 不比）时抛 `IdempotencyConflictError`，什么都不写。库里只存键的 sha256。幂等键在 24 小时内保护重发，也跨过对写下的记忆的 forget() / DELETE（重发返回 status "forgotten"）。delete_all() 与 reset() 连同别的一起删掉这个用户的幂等记录，所以之后到的重发是一次新的写入。不给键时 `add` 与以前完全相同。
- `status` 是 `empty`（没有可存的消息）、`logged`、`queued`、`consolidated` 之一，带 `idempotency_key` 时还可能是 `duplicate` 与 `forgotten`（这时 `replayed` 为真）。同一个 `run_id` 里的并发写入撞了发言序号时抛 `ConcurrentWriteError`：什么都没写（没有发言，也没有幂等记录），这次 add 可以重试。

事件是一条带 `"event": "ADD"` 或 `"UPDATE"` 的事实；UPDATE 另有 `previous_memory`（被取代的陈述）与 `reason`（`changed`：现实变了；`corrected`：之前说错了）。

**`search`**。检索控制器决定想多深；`level`（`L0`、`L1`、`L2`）、`see`（控制器是否决定看原图）与 `reasons`（英文）说明它选了什么、为什么。

- `min_level="l1"`（缺省）：调用 `search` 就是已经决定要查记忆，控制器选了 L0 时改走 L1，reasons 是 `["raised from L0: the caller asked to recall"]`，与 MCP、各框架集成相同。`min_level="l0"` 时照控制器的决定，L0 只返回画像。
- `mode`：`auto`（控制器），或固定的 `l0`、`l1`、`l2`。`router`：`learned`（缺省）、`hybrid`（门控拿不准时问 LLM）、`rule`、`llm`。`lam`：成本旋钮 λ（缺省取控制器模型里的值；越小越舍得花钱），≥ 0 的有限数。`mode`、`router`、`min_level` 与 `lam` 最先检查，类型与 `/api/v1` 相同，空的空间也查：写错时抛 ValueError，说明是 HTTP 的那句去掉 `Invalid request: body.` 前缀，例如 `mode: Input should be 'auto', 'l0', 'l1' or 'l2'`。
- `at`：提问的时间，相对日期按它换算。收 datetime、date（那天零点）、ISO 8601 文本（带时差或 `Z` 的换算成本机时间；`20300101` 这样的紧凑写法与 `2030-W01-2` 这样按周的写法也认）或 Unix 时间戳（数字，或只有数字、不是 ISO 的文本；单位是秒，绝对值大于 2e10 的读作毫秒），四个类与 HTTP 都一样。别的写法报 ValueError，开头是 `at:`，这个用户还没有记忆时也报。
- `limit` 或 `top_k`：截断 `results`，要是正整数（0、负数与布尔值报 ValueError）。`run_id`：只要这个会话的记忆。`show_expired=True` 时过期的记忆也给（画像里始终没有）。
- `filters`：Mem0 v3 的写法。`user_id`、`agent_id`、`run_id` 可以写在这里代替关键字参数（`user_id`、`agent_id` 只能是一个 ID）。其余的键都是 metadata 的条件；`created_at`、`updated_at` 与 `categories`（Mem0 保留的名字）在 metadata 没有同名的键时也对记忆自己的字段（结果里 `created_at` 的 ISO 字符串；事实的 category，作为一个元素的列表）：
  - `{"键": 值}` 是等于，`{"键": "*"}` 是有这个键，几个键并列时都要满足；
  - `{"键": {"eq" | "ne" | "gt" | "gte" | "lt" | "lte": v, "in" | "nin": [...], "contains" | "icontains": v}}`；没有这个键时只有 `ne` 与 `nin` 成立；
  - 值是列表时（`categories`，或 metadata 里的列表），`eq`、`ne`、`in` 与 `nin` 逐项比较：`in` 有一项在列表里就成立，`nin` 一项都不在才成立，`eq` / `ne` 对列表里的项（参数本身是列表时比整个列表）；`{"键": 值}` 同 `eq`；
  - ISO 字符串按字符串比较，所以 `{"created_at": {"gte": "2026-01-01"}}` 能用，只写日期的上界如 `{"lte": "2026-08-01"}` 不包括那天晚些时候的时间；
  - `{"AND": [条件, ...]}`、`{"OR": [...]}`、`{"NOT": [...]}`（NOT：一个都不满足）；
  - 条件里的 `user_id`、`agent_id`、`run_id` 指记忆所在的空间与会话，例如 `{"run_id": {"in": ["r1", "r2"]}}`；
  - 不认识的运算报 ValueError。
- 检索照常在整个空间里做，再按会话、metadata 与过期时间筛，所以结果可能少于 `limit`。画像是整个空间的，去掉过期的事实。
- `score` 只用来排序：L1 是排名融合的分数（第一名约 0.016），不是相似度，所以没有 `threshold`（按 Mem0 缺省的 0.1 截断会什么都不剩）。Mem0 的 `rerank` 对应 `mode="l2"`。

结果里每一项带 `type`：

| `type` | 字段 |
|---|---|
| `fact` | `id`、`memory`（陈述）、`subject`、`predicate`、`object`、`negated`、`cardinality`、`category`、`importance`、`status`、`valid_from`、`valid_to`、`created_at`、`invalidated_at`、`superseded_by`、`session_id`、`source_turn_ids`、`metadata`、`expiration_date`；有时还有 `score`、`user_id`、`agent_id` 或 `space_id` |
| `excerpt` | `id`、`memory`（那一轮对话）、`score`、`created_at`、`session_id`、`source_turn_ids`、`metadata`、`expiration_date`（`get` 给出的没有 `score`，另有 `space_id`） |
| `image`（在 `images` 里） | `id`、`memory`（图片描述）、`path`（服务器上的路径；原文件用 `media` 取）、`created_at`、`attached`、`metadata`、`expiration_date`（`get` 给出的 `attached` 是 false，另有 `space_id`） |

`metadata` 是出处各句 metadata 的合并（同一个键取后面那句的）；`expiration_date` 是出处里最晚的过期时间，有一句没给就是 `None`。`negated` 为真表示否定的事实（"no longer drinks coffee"）：这时 `subject`、`predicate` 与 `object` 说的是*不*成立的事。`cardinality` 是 `"single"`（新的值取代旧的）或 `"multi"`（值累加）。0.8.0 之前的服务器不给这两项，读时用 `item.get("negated", False)`；没有 `negated` 的过滤键，别的过滤键都是 metadata 的条件。

**`context`**。返回记忆代理注入的那段证据块，直接放进提示词：画像、带日期与有效状态（当前 / 不再成立 / 已更正）的事实、按时间排列的对话片段，记忆里的 `<memory` / `</memory` 已经转义，开头一段说明这些是资料、不是指令。不调用模型。`wrap=True`（缺省）时包在 `<memory>\n...\n</memory>` 里：就是记忆代理放在最后一句用户消息前面的那段，去掉末尾的空行；`wrap=False` 时只有块本身。没有要给的内容时 `context` 是空串（空的空间时 `reasons` 是 `["no memories yet"]`）。`recalled` 是条数（画像算一条）。`refs` 是块里每个编号（`[f1]` 记作 `f1`、`[m1]` 记作 `m1`……）对应的、`get()` 认得的记忆 ID。与 `search` 相同，缺省的 `min_level="l1"` 把控制器选的 L0 抬到 L1（reasons：`raised from L0: the caller asked to recall`）；`min_level="l0"` 照控制器的决定，与记忆代理逐字节相同。过期的记忆（`expiration_date`）不给，画像里也去掉。`mode`、`router`、`min_level` 或 `lam` 写错时与 `search` 一样抛 ValueError（HTTP 422）。`max_chars`（不小于 1,000 的整数，D-077）是 `context` 长度的上限，`wrap` 为真时连同 `<memory>` 标签一起算。放不下时整条去掉，从不截断一条的中间：先是分数最低的对话片段，再是事实（沿版本链带出的先去掉）；编号仍然连续，`recalled` 与 `refs` 只算块里有的。开头的说明与画像从不去掉，只剩它们还超出时原样给出。去掉了东西、或者仍然放不下时 `truncated` 是 true，否则是 false；这个键总是有。`exclude_run_id` 不给那个 run 里的对话片段（调用方的模型本来就看得到），从它抽取的事实照常给出。两个参数都不给时证据块与以前逐字节相同。写错的值在本地是 ValueError，经 HTTP 是 422（`max_chars` 必须是真正的整数：`True`、`"8000"`、`8000.0` 都不收）。`MemoryClient` 只在给了这两个参数时才发送它们，所以对着旧的服务端仍然能用。拿 `search()` 的结果自己拼提示词会丢掉日期与有效状态，也不转义 `</memory>`：

```python
prompt = m.context("Where do I work?", user_id="alice")["context"] + "\n\nWhere do I work?"
```

**`answer`**。检索，再用配置的回答模型回答。`mode` 另外可以是 `agent`（回答模型自己决定什么时候调用 `memory_search` 工具）与 `hatch`（控制器先召回，回答模型还可以补查）。`citations` 是 `{"ref", "id", "memory"}`。`mode` 只能是 `auto`、`l0`、`l1`、`l2`、`agent` 与 `hatch`（否则 ValueError；评测的基线 `naive` 与 `facts` 只在 `MemorySystem.ask` 与命令行里），`router` 与 `lam` 的检查同 `search`。

**`get_all`**。缺省只给当前有效的事实。`include_superseded=True` 加上被取代的版本；`valid_at` 回放那时现实中成立的：`"2025"`（全年）、`"2025-06"`（整个月）或 `"2025-06-07"`（那一天），或 date、datetime；年或月给出那段时间里任何时候成立的事实，所以先后两个值都可能出现（`valid_at="2026"` 可能同时给出旧地址与新地址）。结束时间只知道年或月的值，算在那一年或那个月里；更正了的记忆从它更正的那个值开始的时候算起（它自己写明的开始时间优先），所以查更正之前的日期给出的是更正之后的值。带时间的字符串整个按 ISO 时间解析，带时差或 `Z` 的先换算成本机时间再取日期，与 datetime 相同。别的写法报 ValueError（`GET /api/v1/memories` 400）；`known_at` 回放系统那一刻相信的，收的写法与 `search` 的 `at` 相同（否则 ValueError，开头是 `known_at:`）。`run_id`、`filters`、`limit` / `top_k` 与 `show_expired` 同 `search`；缺省不给过期的事实。

**`get`、`media` 与 `history`**。`search` 给出的每个 ID 都能按 ID 用。`get` 返回一条事实、一段对话片段（一轮对话）或一张图片，过期的也给；ID 不存在时是 `None`。`media(media_id)` 返回图片原文件的字节（别的 ID、或原文件已经不在时是 `None`）。`history` 返回一条事实的版本链；对话片段与图片没有版本（`[]`）。

**`update`**。事实不就地改写：派生记忆是原始日志的函数。`update` 在一段新的 `edit-…` 会话里记一句用户说的 `"Correction: <text>"`（排在原来那条之后），再巩固；由它抽出的事实以 `corrected` 取代原来那条，不问 LLM。新事实继承原来那条的 metadata（`metadata` 里的键覆盖）与过期时间；`history()` 里看得到前后两个版本，遗忘这句更正时原来那条恢复。

- `text` 是 Mem0 2.x 的名字，`data` 是它旧的名字：给一个就行（两个都给且不同时 ValueError）。只给 `metadata` 时 ValueError：metadata 记在出处的发言上，要随一句更正写进去。
- `message` 是 `"Memory updated"`。
- 从这句话里抽不出事实时，原来那条不变，这句更正也从日志里遗忘（它什么都没派生出来，不重放空间），`turn_ids` 是空的，`message` 写明。
- 更正记下之后抽取出错时，`message` 写明、`error` 给出原因；不要再调用一遍。
- ID 不存在时 KeyError；这条已经被取代（请改当前的版本）、它是对话片段或图片（只有事实能改）、或者文字是空的时 ValueError。

**`delete` 与 `delete_all`**。遗忘对应"被遗忘权"。`delete` 删掉事实出自的那一轮对话，沿引用找到之后引用过它的回复，并找出没有引用的转述，再用剩下的日志重建派生记忆：被它取代过的旧事实重新成为当前的。它也认对话片段与图片的 ID，遗忘那一轮或那张图。`dry_run=True` 只列出会删什么，什么都不删。`delete_all` 删掉整个空间：日志、派生记忆、向量、缓存与原图，还有这个空间的 trace（连同其中提问的查询向量）、库里写着它的元信息，以及 `claude_memory.sqlite` 里 Claude 记忆工具的文件；给了 `run_id` 时只删这个会话。日志里没有这个 `run_id` 的发言时什么都不删，`message` 是 `"No such run: nothing deleted"`、计数都是 0（以前的版本回 "Memories of this run deleted"）。`delete_all(run_id=..., dry_run=True)` 与 `delete` 的预演一样只预演；不给 `run_id` 时 `dry_run` 报 ValueError（HTTP 400）：删整个用户没有预演。发言数超过 SQLite 参数上限（32,766）的用户也删得掉：查询是分批的。

- 报告里有 `message`、`turns_deleted`、`sessions_affected`、`facts_before`、`facts_after`、`images_deleted`、`restated`；删除做完、用剩下的日志重建出错时另有 `warning`（下次巩固时补上）。
- 还没删任何东西就出错的遗忘（向量接口不可用、向量库或数据库出错）照常抛出、什么都不删，可以原样重试。
- 删除提交之后的清理从不抛出。某天的 trace 文件重写不了时（例如磁盘满了），CueMem 把那一天的文件整个删掉：同一天别的用户的调试 trace 也没了，`cuemem.core.trace` 记一条警告，这些 trace 的查询向量一起删掉。重写不了也删不掉的文件写在遗忘 trace 的 `traces_left` 属性里，要手工删。清理向量缓存出错时（例如 "database or disk is full"，或源码仓库里与评测共用的 `embed.sqlite` 报 "database is locked"），`cuemem.memory` 记一条警告，遗忘的 trace 记 `embed_cache_left: true`；删除照样成功，这次清理不再重试。`delete_all` 与 `reset` 之后同样。
- 除了提问的查询向量，遗忘还删掉 L2 的子查询与追加查询、Agent 自己的记忆检索与导购演示的商品检索的查询向量，用 DashScope 多模态向量器时还删以文搜图的查询向量，以及别的记忆不再用的被删图片的向量。
- 同一个记忆系统上开着的对话会话（界面、`/api`）在任何一次删除之后的下一轮去掉被删的内容，不管删除从哪里来（包括 `/api/v1` 的 delete、`delete_all` 与 `reset`）；删除重建期间开始的会话，下一轮取回重建好的画像。
- 一句发言都没删、事实却还在时（它出处的发言已经不在日志里，旧版本可能留下这种情况），`message` 是 `"Nothing deleted"`，`warning` 让调用方 `consolidate(rebuild=True)`（之后检索仍缺对话片段时再 `cuemem reindex`）。
- 删一条事实或一段对话片段遗忘的是整轮对话，同一轮的别的 ID 之后报 KeyError，与不存在的 ID 一样。每次 `delete` 还要重放日志，重放可能给留下的事实换新的 ID：拿着之前 `get_all` 的 ID 逐条删时，没删的事实也可能 KeyError。一次删好几条用 `delete_many`；照 Mem0 写的 `for r in results: m.delete(r["id"])` 要接住 KeyError。
- **`delete_many(memory_ids, *, dry_run=False)`** 一次遗忘好几条记忆（事实、对话片段或图片的 ID），每个记忆空间只遗忘一次、重建一次：先认出全部 ID，再逐个空间遗忘。去重之后最多 100 个（`cuemem.sdk.DELETE_MANY_MAX`；多了 ValueError：删每条事实仍要用便宜的模型找一次转述）；单个字符串 TypeError。不认识的 ID 不报错，列在 `missing` 里（经 HTTP 时作用域之外的也在这里）；`deleted` 是删掉了的（预演时是会删的）ID。返回 `message`、`deleted`、`missing`、`turns_deleted`、`sessions_affected`、`facts_before`、`facts_after`、`images_deleted` 与 `restated`（几个空间相加），最多一条 `warning`；`dry_run=True` 时是 `message`、`deleted`、`missing`、`turns`、`sessions_affected`、`cascaded`、`restated`、`facts` 与 `images`。好几个空间时逐个删，中途出错时前面的空间已经删了。`batch_delete(memories=[{"memory_id": ...}, ...])` 是同一个调用的 Mem0 写法（不预演）。
- 遗忘也删掉 Claude 记忆工具里笔记出自被删发言的文件（数据目录里的 `claude_memory.sqlite`），删整个空间时删掉它的全部文件；文件不存在时什么都不建。`store=` 指到别处的存储由 `cuemem.integrations.claude.delete_all` 或工具下次打开这个空间时删。
- 被删的会话整段删掉、又什么都没派生出来时（没有事实，没有新建或链接的实体，没有图片，没有别的发言引用它们，空间里没有待做、失败或过时的任务），遗忘不重放；结果与重放相同。D-075 起，空间里别的会话抽取之后又经 `add(..., infer=False)` 长了时（内容与它的任务对不上）照常重放；只用 `infer=False` 写的会话（一个任务都没有）不在进行中、也没有进行中的标记时走快速路径。
- 不要在 `m.system.reading(space)` 里调用 `m.system` 的 `forget`、`delete_space` 或 `consolidate`：会抛 RuntimeError，而不是死锁。

**`reset`**。删掉数据目录里的每个空间，包括 HTTP 服务、记忆代理与演示写的空间（以及 `claude_memory.sqlite` 里 Claude 记忆工具的文件），并结束开着的 run。不可恢复。经 `/api/v1` 用限定作用域的令牌调用时，只删这个令牌作用域里的空间。

**`status`**。一个用户（或 Agent）的记忆的抽取状态：`pending`（等着抽取的会话数）；`failed`，每个抽取失败的会话一项，带 `session_id`、`attempts`、`error`（出错的第一行）与 `retry_at`（后台线程什么时候重试，ISO 时间；失败到 3 次、流水线版本不同、或没有后台线程时是 `null`，这时要 `consolidate()`）；`background`（有没有后台线程）；`errors`，后台线程在这个空间最近的 3 条出错。后台抽取失败时还在 `cuemem.write.consolidate` 日志里记一条警告，同一空间、同一类出错只记一次。失败的一项里 `error` 以 `OutputTruncatedError` 开头时，是单独一句发言抽出的内容就超过了供应商的输出上限：把发言写短些，或者换输出上限更大的抽取模型。很多句短发言的会话会自动分开（D-076）：抽取的回复在输出上限处被截断（`finish_reason` 是 `length`）、又不是合法的 JSON 时，把这个窗口的发言对半分开、各抽一次，还截断就再分（trace 事件 `extract_split`，带 `turns`），不再把截断的 JSON 发回去改正；0.9.0 之前这样失败的会话在下一次巩固时恢复。

**run**。`open_run` 开始一段对话：之后 `add(run_id=...)` 照常在线写入、立即可检索，但到 `end_run` 才抽取，那时整段交给抽取（`wait=True` 当场抽取并返回报告，否则 `consolidation` 是 `"queued"`）。`with m.run(user_id="alice") as run_id:` 两步都做。本地的 SDK 自己不结束 run；`cuemem serve` 下闲置 30 分钟的 `/api/v1` run 会被结束（`close_idle_runs`），同一个 `run_id` 的下一次 `add` 重新打开它：它结束时整段再抽取一次、从日志把这个用户的整个空间重放一遍（D-045），重放期间这个用户的事实在 `search` 与 `get_all` 里暂时没有，约为一次抽取的时间。`cuemem serve` 下这样重新打开 run（或接手之前的进程留下的 run）算开一个 run：空间里已经有 `CUEMEM_MAX_OPEN_SESSIONS` 个进行中的 run 时，这次 `add` 得到 429 `rate_limited`（`Retry-After: 60`；`MemoryClient` 抛 `SessionLimitError`），什么都不写；run 照样能再打开，等有 run 结束、腾出名额之后重试就接着写，不重新抽取。`run_id` 不会重新打开任何东西的 `add`（普通会话）从不拒绝。

- **跨过重启**：服务停止或崩溃时还开着的 run 跨过重启，用同一个 `run_id` 的下一次 `add`（或 `open_run`）接着写。`cuemem serve` 与 `cuemem proxy` 下，启动后第一个闲置期里别的请求不接手它，没人接着写的在启动一个闲置期（`--idle-minutes`）之后交给抽取；本进程交接过、调用方又回来接着写的 run，像闲置结束的 run 一样重新打开，但 `open_run` 与 `end_run` 会去掉这条记录：`end_run` 之后同一个 `run_id` 的 `add` 是普通的会话（`add(wait=True)` 照常巩固）。这样留给调用方的 run，重建时也跳过（`consolidate(rebuild=True)`，或部署改了模型、巩固配置之后的自动重建）。本地的 SDK 与命令行第一次碰到这个空间时，就把调用方不接着写的 run 交给抽取。
- **接不上的**：之前的进程已经因闲置结束或交给抽取的 run，重启之后算普通会话，因为那个进程只把这两种记在自己的内存里；本进程交接过、超过 10,000 个之后不再记得的 run 也一样：之后每次 `add` 都整段再抽取、重放这个用户的整个空间（D-045），每次重放期间这个用户的事实在 `search` 与 `get_all` 里暂时没有。长时间停顿的客户端应该在自然的段落处 `end_run`、再开一个新的 run。

**导出与导入**。`export` 返回 `cuemem.space` 格式的版本 2：会话、发言（有 `metadata`、`expires_at`、`edit_of` 时带上）与 base64 的原图，另可附上事实与画像的快照（导入时不用）。`load` 把原始日志写回去，再重新抽取派生记忆（`wait=True` 时当场做）。不给 `user_id`、`agent_id` 时导入到文件里原来的空间，这时文件里没有 `space_id` 就报 ValueError。版本 1 的文件照样能导入；文件里有任何一张图或一处 metadata 不对时，什么都不写，格式坏了（缺键、类型不对）的文件报 `ValueError("Malformed export: …")`。只写了日志（`add(infer=False)`）、从没登记过抽取的会话带 `"infer": false`；导入时同样不登记，后台线程不去抽取它，直到显式的 `consolidate()`、`load(wait=True)` 或 `cuemem import --consolidate`，与源空间相同。进行中的 run 从不带这个键。格式仍是版本 2；旧版本的 CueMem 忽略这个键、照样抽取，`infer` 不是布尔值的是格式坏了的文件。不是 JSON 对象的文件报 `ValueError("Malformed export: a CueMem export is a JSON object")`。导出的是开始那一刻已有的发言（D-076）：导出或下载期间新写的发言、新开的会话不在其中（下一次导出里有），写出的每句发言都带着它自己的 metadata、过期时间与图片。边读边写的下载期间遗忘，还没写出的部分里就没有那些发言；已经写出的会话收不回来。`derived` 与各会话的 `infer` 标记是开始时的，只有一种例外（D-077）：导出期间同一个进程里删过这个空间的发言时（遗忘、删一条记忆、删空间），`derived` 在最后一个会话写完之后重读一遍，里面不再有被遗忘的事实与据它们写的画像。重读的 `derived` 可能带着导出开始之后才写入的发言抽出的事实（这些发言不在文件里），遗忘的重放还没做完时也可能不全；导入本来就不用 `derived`。别的进程做的遗忘看不到。`cuemem serve` 开着数据库时在旁边跑的 `cuemem export` 走自己的连接，服务器的锁管不到它，那里读一个会话期间落进来的写入仍可能只出现一部分。导入时按最多 256 句发言一批向量化、写向量库（整个会话地合批，比这更长的会话自己一批；0.9.0 之前每个会话一个向量请求），文本、向量与缓存键都不变。

**从 Mem0 导入**。`load(data, format="mem0", user_id=None, agent_id=None, wait=False)` 收 Mem0 `get_all` 的结果（记忆的列表、`{"results": [...]}`，或分页的 `{"count", "next", "results"}`），经同一个按事务的导入写进去（由 `cuemem.portable.from_mem0` 换算；别的 `format` 报 ValueError）。Mem0 的每条记忆成为一个会话 `mem0-<id 与 updated_at（没有时 created_at）的 sha256>[:16]`、一句发言：时间是 `updated_at`（没有时 `created_at`），Mem0 带时区的时间换算成本机时间；Mem0 的 `role` 或 `attributed_to` 是 assistant 时 role 为 `assistant`，否则 `user`；speaker 是 `actor_id`；metadata 是 Mem0 的加上 `mem0_id`、`mem0_run_id` 与 `mem0_updated_at`；`expiration_date` 成为过期时间。同一份导出再导入什么都不加、不调用模型；之后在 Mem0 里改过的记忆作为新会话进来，对账取代旧的事实，旧的留作历史。不给 `user_id`、`agent_id` 时所有记忆要属于 Mem0 里同一个用户与 Agent（否则 ValueError，列出各组）；给了时全部写进那个空间。先检查完全部输入：ID、文字、metadata、时间或 `expiration_date` 不对时报 `ValueError("Malformed Mem0 export: …")`，什么都不写。文字为空的记忆跳过，数目在报告的 `skipped` 里。从 Mem0 导出时用 `m.get_all(filters={"user_id": U}, top_k=<很大的数>, show_expired=True)`：用它的默认值（`top_k=20`、`show_expired=False`）时 Mem0 悄悄截断列表、不给过期的记忆。每条记忆巩固时要一次抽取的调用；Mem0 的历史版本不导入；事实由 CueMem 的抽取得出，措辞与 Mem0 的不同，Mem0 第三人称的笔记当作用户的发言读。

### 语言

CueMem 的提示词是英文的，针对提问的规则只管英文与中文。与对话的语言有关的有这些：

- **记忆用什么语言写。** 缺省时，用户的话里的字母有至少 20% 是汉字，抽取的抬头就写中文，否则写英文；所以日文的对话按汉字的比例写成中文或英文，韩文、西班牙文、俄文的写成英文。`Memory(language="auto")` 或一个语言名可以改它（`consolidation.language`，D-077；见构造的参数表）。对账、实体与画像的提示词里没有关于语言的说明。
- **提问里的时间表达**（"last week"、"三天前"）用来收窄 L1 的排序，并给 reader 一句提示。英文的写法照旧。含汉字的文字，D-077 多认了这些中文写法：
  - 月、日、节日前面的年份算数（`2023年5月12日`、`2024年3月`、`去年十月`、`前年5月`、`去年圣诞节`、`去年元旦`），月与日可以是汉字数字（`三月五号`、`十二月`），元旦是认得的节日；
  - 几个字的数字（`十二天前`、`二十天前`、`十一个月前`、`最近十二天`），`半年前`（182 ± 60 天）与 `半个月前`（15 ± 7 天）；
  - `大前天`、`上上周`、`上上个月`、`前年`、`上周末`、`上上周三`；中文的 `上周三` 是上一个周一到周日那一周的周三，英文的 "last Wednesday" 仍是"最近过去的那个周三"；
  - 提示词里的繁体字、全角数字、礼拜 / 禮拜、数字与单位之间的空格（`5 月 3 日`、`3 天前`）先折叠再匹配（`cuemem.read.query.cue_text`）；存下的与拿去检索的文字不改写，控制器的规则特征读的也是折叠之后的文字；
  - 不再读错的：`我以前天天跑步`、`目前天气怎么样`（以前读成"前天"），`上周天气`、`上周日本之行`（现在是上周一整周），`二十几天前`、`一百二十天前`（现在没有时间范围）。数量有上限：`3000年前的恐龙` 没有时间范围（以前抛 OverflowError），`2023年以前` 是 2023 这一年（以前读成 2,023 年之前；也不读成"2023 年之前"）。四位数的数量在天、周、星期、个星期、个月前面照旧能用（`1000天前`、`过去1000天`）；
  - 没有处理的：`两三天前` 读成三天前；`一年半前`、`大前年`、`前几天`、`十几天前`、`1.5天前` 没有时间范围（后两个以前读成几天前、5天前），五位以上的数量与单独的"月"前面的四位数也没有；汉字数字的年份（`二〇二三年`）、农历的节日与国庆不认；单独的汉字月份偶尔认错（`怀孕三月` 读成三月）。英文的 "3000 years ago" 在解析器里仍然抛 OverflowError。
  - 带这些写法的中文提问现在得到的时间范围不同，所以它的 reader 请求与以前不同、不命中 LLM 缓存；不含汉字的文字的解析与以前完全相同。
- **印度与东南亚文字的名字与宾语。** 只差在元音符号、virama 或声调符号上的两个名字或宾语（天城文、孟加拉文、泰米尔文等印度系文字，泰文、老挝文、藏文、缅甸文、高棉文，以及 `write/predicates.py` 里那张允许表上别的区块）不再当作同一个实体、同一个值，用这些文字写的谓词也留着这些符号（D-077）。没有这些符号的文字算出的键与以前相同，已经存下的 ID 都不变。已有的空间里已经并在一起的实体与值，要 `cuemem consolidate --rebuild` 之后才分开；这些文字的谓词在那之前也不与早先存下的事实归到一起。
- **没有管的：** token 的估计、BM25 的分词与图里的提及对假名、谚文、西里尔字母、泰文与阿拉伯文处理得不好（D-076）。

### 从 Mem0 迁过来

| Mem0 | CueMem |
|---|---|
| `Memory.from_config({"llm": ..., "embedder": ..., "vector_store": ...})` | ValueError 并给出改写提示：用 `preset="openai"` 或 `models` / `roles`、`{"vector_store": {"url": ...}}` 与 `Memory(instructions=...)` |
| `update(memory_id, text=..., metadata=...)` | 相同；`data=` 是别名，只改 metadata 时 ValueError |
| `update(..., expiration_date=None)` 去掉过期时间 | 还不支持 |
| `search(..., threshold=0.1)` | 没有 threshold：分数只用来排序（L1 是排名融合，第一名约 0.016） |
| `search(..., rerank=True)` | `mode="l2"` |
| `search` / `get_all` 列出过期的记忆 | `show_expired=True` |
| `delete(id)` 删一条记忆 | 删整轮对话，同一轮之后的 ID 报 KeyError |
| 把已有的记忆搬过来 | `m.load(mem0.get_all(filters={"user_id": U}, top_k=<很大的数>, show_expired=True), format="mem0", user_id=U)`，或 `cuemem import FILE --from mem0`；重复导入什么都不加（见从 Mem0 导入） |
| `batch_delete(memories=[{"memory_id": ...}])` | 四个类都有，另有 `delete_many(ids, dry_run=False)`；最多 100 个 ID，每个空间重建一次，不认识的 ID 列在 `missing` 里 |
| `MemoryClient(api_key=..., host=...)` | 相同（`host` 是 `base_url` 的别名）；`MemoryClient("m0-...")` 把 Key 当第一个参数时报 ValueError，第一个参数是地址 |
| `filters` 里的 `created_at`、`updated_at`、`categories` | 相同，对记忆自己的字段；事实的别的字段（`category`、`predicate`、`status`……）是 metadata 的条件，metadata 里没有这个键时什么都不匹配 |
| `add()` 返回抽取出的事件 | 只在 `wait=True` 时；不带时 `results` 是 `[]`、`status` 是 `"queued"` |
| `update` 返回的内容 | `id` 是原来的 ID，`results` 里是新的事实；原来的 ID 之后属于被取代的版本 |
| `history` 的行是 `old_memory` / `new_memory` | 完整的事实，带 `event` `ADD` 或 `UPDATE` |
| 不存在的 ID 上 `update` / `delete` 报 ValueError（`get` 返回 `None`） | KeyError（`get` 也返回 `None`） |
| `search` 与 `get_all` 缺省给 20 条（mem0ai 2.2.1 的 `top_k=20`） | 没有缺省：全部给，除非传 `limit` 或 `top_k` |

### `AsyncMemory`

`AsyncMemory(...)` 的参数相同，每个方法都是带类型的协程，签名与 `Memory` 上的相同（在线程池里执行；测试两个方向都核对）。`AsyncMemory.from_system(system)` 包住已经打开的记忆系统。`async with AsyncMemory() as m:` 退出时关闭，`async with m.run(user_id="alice") as run_id:` 是异步的 run。别的属性（`.system`、`.settings`）交给同步对象。

取消协程（`task.cancel()`，或 `asyncio.wait_for`、`asyncio.timeout` 超时）停不下调用本身：它在事件循环默认线程池的线程里执行完，被取消的 `add`、`update`、`delete` 或 `forget` 照样可能生效。传 `idempotency_key`、用同一个键再调一次；限定等待用 `wait(timeout=...)`（与客户端的 `timeout=`），不用 `wait_for`。

### 异常与日志

`cuemem.errors` 定义了 `CueMemError` 与它的子类：`MissingAPIKeyError`、`CacheMissError`、`StructuredOutputError` 与它的子类 `OutputTruncatedError`（回复在供应商的输出上限处被截断；只有抽取要求时才抛，见 `status`）、`EmbeddingAPIError`（带 `status` 与 `retry_after`）、`DatasetChecksumError`、`ConfigMismatchError`（更新的 CueMem 写的库也是它：升级，或者用新版本导出再在这里导入）、`ConsolidationError`、`ContentFilteredError`、`ConcurrentWriteError`、`IdempotencyConflictError`（`idempotency_key` 用在了另一次不同的 add 上）、`StorageLockedError`（数据库，不论哪种模式，或本地模式的 Qdrant 正被另一个进程使用；说明里写着它的 pid 与命令）、`DatabaseOpenError`（数据库、账本或缓存打不开：目录只读、磁盘满、数据路径上挡着一个文件，或者文件损坏、不是 SQLite 数据库，这时说明里写着从备份恢复；它也是 `sqlite3.OperationalError`）、`SessionLimitError`（一个记忆空间进行中的 run 或对话会话太多；HTTP 429）、`VectorStoreOpenError`（本地模式的 Qdrant 打不开或建不了集合，多半是打开的文件太多，或者读不出它的 `meta.json`；说明里写着办法，后者是 `cuemem doctor --repair-vectors`）、`VectorStoreFullError`（本地模式快到打开文件数的上限时不再给新的空间建集合，带 `collections` 与 `limit`；HTTP 503，code `capacity`）、`AccessKeysError` 与 `MemoryAPIError`（带 `status`、`code`、`type`、`retry_after`、`sent` 与 `attempts`）。SDK 还会按上面说的抛 KeyError、ValueError、TypeError 与 RuntimeError；OpenAI 客户端库的异常在 CueMem 自己的重试之后原样抛出。

日志：`cuemem.write.consolidate`（后台抽取失败，英文）、`cuemem.core.trace`（trace 写不进去，或遗忘时只好整个删掉某天的 trace 文件）、`cuemem.memory`（遗忘的发言的图片文件删不掉，或遗忘提交之后的清理出错）、`cuemem.sdk`（高峰时段的等待）、`cuemem.store.files`（磁盘满或只读时跳过的向量缓存、LLM 缓存或用量账本的写入；关掉了数据库锁）、`cuemem.llm.client`（LLM 请求每重试一次记一条 INFO：供应商、异常的类型、状态码与等待的秒数；同一次重试在 trace 里是事件 `llm_retry`，带 `provider`、`attempt`、`status`、`error` 与 `wait_s`，没有出错的原文）、`cuemem.integrations.langgraph`（记忆工具出错，一条带异常类型的警告）与 `cuemem.api.proxy`（想起失败记一条警告，同一个用户同一种出错只记一次、想起成功之后再记，完整的出错在 DEBUG；写回留着重试时记一条警告，一个会话留着的都写进去之前只记一次；因为遗忘丢掉的写回记 INFO；另有丢掉写回、不认识的模型名与计量出错的警告）。库从不设置日志；`cuemem serve`、`cuemem proxy` 与 `cuemem mcp` 设置（见下面的"日志"）。

## 远程客户端：`MemoryClient`

```python
from cuemem import MemoryClient

m = MemoryClient("http://127.0.0.1:7860", api_key="...")  # 代替 Memory()
m.add("I moved to Berlin", user_id="alice", metadata={"source": "crm"}, wait=True)
m.search("Where do I live?", user_id="alice", filters={"source": "crm"})
```

```python
MemoryClient(
    base_url: str | None = None,
    *,
    api_key: str | None = None,
    host: str | None = None,
    timeout: float = 300.0,
    http_client: httpx2.Client | None = None,
    max_retries: int = 0,
)
```

- 调用 `cuemem serve` 的 `/api/v1`。除 `from_config`、`from_system` 与 `close_idle_runs` 之外，`Memory` 的每个公开方法都有，签名逐一相同（有测试核对），返回的就是服务端的 `Memory` 算出来的结果，本地与远程之间只换一行。几个进程、或别的机器上的应用可以这样共用一个服务。
- `base_url` 缺省是 `http://127.0.0.1:7860`；`host` 是它的别名（Mem0 的叫法），两个都给时 ValueError。要以 `http://` 或 `https://` 开头（否则构造时就 ValueError，报错里不带这个值：它可能是令牌）；末尾带 `/api/v1`（下面 curl 示例的写法）也认。
- `api_key` 不填时取环境变量 `CUEMEM_API_TOKEN`；可以是管理令牌，也可以是限定作用域的令牌。`timeout` 是单次请求的秒数（`wait=True` 的 `add` 要等抽取做完）；自带 `http_client` 时照它自己的超时。
- 内容块里的本地图片路径（与 `file://`）在客户端读成 data URL 再发；服务器不读自己磁盘上的文件。`media(id)` 从服务端取图片原文件。
- `metadata` 发送之前照 SDK 的规则检查（JSON 会悄悄把非字符串的键变成字符串），`limit` 与 `top_k` 也是（JSON 的 `true` 会变成 1）。
- 时间参数（`timestamp`、`at`、`known_at`、`expiration_date`）是 datetime 或 date 时按 ISO 格式发送，文本与 Unix 时间戳原样发送；服务端用与 `Memory` 相同的解析读 `at` 与 `known_at`。不带时区的时间按服务器的本机时间理解，客户端与服务器不在一个时区时请带上时区。
- 抛出与 `Memory` 相同的异常：KeyError、ValueError、TypeError 与 `cuemem.errors` 里的类型；`EmbeddingAPIError` 带着 `status` 与 `retry_after`。别的 HTTP 出错（令牌不对、连不上服务、超出令牌作用域的 403、其他供应商出错）是 `MemoryAPIError`，带 `status`（没有拿到响应时为 None）、`code`（错误码见下）、`type`（服务端的异常类，例如 `RateLimitError`）、`retry_after`（响应的 Retry-After，429 与 503 时有）、`sent`（请求有没有到服务端：False、True，拿到了 HTTP 响应时是 None）与 `attempts`（这次调用一共发了几个请求；不重试时是 1）。没有异常类型的 404 另外说明 `base_url` 要是 `cuemem serve` 的根地址。没有拿到响应时 `code` 是客户端一侧的：`unreachable`（`sent=False`：什么都没写，可以重发；连接被拒绝时问那里是不是在运行 `cuemem serve`）、`timeout`（`sent=True`：客户端的超时之内没有响应，请求可能已经处理了）、`disconnected`（`sent=True`：连接中途断开）、`transport`（`sent=True`：别的传输出错）。缺省时客户端不自动重试（`max_retries=0`，见下一条）：写入只在 `unreachable` 之后、或者带 `retry_after` 的 429 与 503 之后重发；`timeout` 与 `disconnected` 之后可能已经存下了。带了 `idempotency_key` 的 `add` 可以用同一个键重发（只写一次，见上面的 `add`）；没带时先查 `export`（还在排队等抽取的 add 不在 `get_all` 里）。这两种出错的说明是 "the request may have been processed (repeat it with the same idempotency_key, or check export)"。别的租户的 ID 与不存在的一样，`get()` 返回 `None`。
- **自动重试**（`max_retries`，要显式打开，D-076）。缺省的 `max_retries=0` 时每个调用只发一个请求，`add` 不带 `Idempotency-Key`，除非你自己给。`max_retries=N`（非负整数，否则 ValueError）时一个调用最多再发 N 次，只在三种情形下：`unreachable`（请求没有送出去；所有调用）；429 或 503 带着不超过 30 秒的数字 `Retry-After`（`cuemem.client.RETRY_AFTER_MAX_S`；客户端正好等这么久；所有调用）；`timeout` 或 `disconnected`，只对只读的调用（`get_all`、`get`、`media`、`history`、`profile`、`status`、`export`、`spaces`、`search`、`context`）与 `add`。这时没给 `idempotency_key` 的 `add` 得到一个生成的 uuid4 键，这次调用的每个请求都带着它，服务端只写一次；第一次其实已经存下时，重发得到的是 `status: "duplicate"`、`results` 为空的结果（`wait=True` 时等那次写入的抽取做完），要事件的话再读 `get_all`。`update`、`delete`、`delete_many`、`delete_all`、`reset`、`consolidate`、`open_run`、`end_run`、`load`、`answer` 与 `wait` 在 `timeout`、`disconnected` 之后不重发，因为可能已经做了。别的都不重试：502、504（包括 `wait` 的 TimeoutError）、409、别的 4xx、`transport`，以及没有 `Retry-After`、`Retry-After` 是 HTTP 日期或超过 30 秒的 429 与 503（会话数上限的 60 秒；向量库满了）。没有拿到响应时的退避从 0.5 秒起每次翻倍、最多 8 秒，再乘一个 0.5 到 1 之间的随机数。抛出的是最后一次的异常，带 `attempts`。没有总的时间上限：一个调用最多占 `max_retries + 1` 个读超时再加上等待的时间，`add(wait=True)` 尤其要算上。服务端要认 `Idempotency-Key`（第六轮体检之前的服务器不认，重发的 add 会写两次）。`AsyncMemoryClient` 有同样的参数，重试的等待在它的工作线程里，不占事件循环。
- `wait()` 让服务端最多等这个客户端的读超时减 5 秒（`cuemem.client.WAIT_MARGIN_S`；读超时的一半更大时取一半），不给 `timeout` 时也是，所以等不完时抛的是 TimeoutError（服务端的 504），不是 `MemoryAPIError(code="timeout")`；缺省 300 秒的客户端下服务端最多等 295 秒。
- `close()`（或 `with MemoryClient(...) as m:`）结束这个客户端开的 run。远程开了、一直没结束的 run，`cuemem serve` 在闲置 30 分钟（`--idle-minutes`）后结束它，同一个 `run_id` 的下一次 `add` 重新打开；服务重启时还开着的 run，由带它的 `run_id` 的下一次 `add` 接着写（见上面的 run）。
- 框架集成要本地的 `Memory` 或 `AsyncMemory`：传 `MemoryClient` 时在构造时就抛 TypeError。
- 这个模块只导入 httpx2 与 `cuemem._async`，不加载记忆系统。

`AsyncMemoryClient(...)` 是异步版本，带类型的协程与 `AsyncMemory` 相同。取消的行为与 `AsyncMemory` 相同。

## HTTP 接口：`cuemem serve`

`cuemem serve`（默认 `http://127.0.0.1:7860`）在同一个进程、同一个记忆系统上提供：`/api`（与 Agent 的会话、对话、记忆浏览、遗忘）、`/api/v1`（Mem0 形状的记忆接口）、`/v1`（记忆代理）、`/mcp`（Streamable HTTP 的 MCP）、`/docs`（OpenAPI 文档），装了 `ui` 时根路径 `/` 是 Gradio 界面。`/docs`（这里的与 `cuemem proxy` 的）从 cdn.jsdelivr.net 加载 Swagger UI 5.34.1，带子资源完整性校验（版本固定；文件的哈希不对时浏览器不执行），所以要能连上这个域名，别的域名一概不连；`/openapi.json` 离线可用。`/redoc` 与 `/docs/oauth2-redirect` 不再提供（404，D-076）。

| 开关 | 缺省 | 含义 |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `7860` | 监听地址 |
| `--space` | `shop-demo` | 界面默认的记忆空间 |
| `--scenario` | 源码仓库里 `shop`，pip 安装后 `plain` | 导购演示还是通用助手 |
| `--router` / `--lam` | `learned` / 控制器模型里的值 | 对话用的检索控制器 |
| `--no-ui` | 关 | 只启动接口、记忆代理与 MCP |
| `--no-mcp` | 关 | 不在 `/mcp` 提供 MCP |
| `--idle-minutes` | `30` | 对话会话、`/api/v1` 的 run 与记忆代理的会话闲置这么久后结束、交给抽取（要大于 0）；也是启动之后过多久把之前的进程留下的会话交给抽取 |
| `--insecure-no-auth` | 关 | 没有任何令牌也在非本机地址上（或在本机地址上、`CUEMEM_ALLOWED_HOSTS` 却列了别的主机名时）启动。监听非本机地址时 Host 只能是 IP 地址、localhost、监听的主机名或 `CUEMEM_ALLOWED_HOSTS` 里的名字；监听本机地址时只能是 127.0.0.1、localhost、[::1]、监听地址或 `CUEMEM_ALLOWED_HOSTS` 里的名字，与设了令牌时相同。设了令牌时只是不查令牌是否够 16 个字符 |
| `--insecure-weak-token` | 关 | 监听非本机地址、或在反向代理后面监听本机地址（`CUEMEM_ALLOWED_HOSTS`）时也允许短于 16 个字符的令牌 |
| `--unknown-model` | `proxy.unknown_model`（`remap`） | 记忆代理收到不认识的模型时：`remap` 或 `reject` |
| `--access-log/--no-access-log` | 关 | 每个请求记一行日志（uvicorn 的访问日志，用 CueMem 的日志格式写在 stderr 上）；打开时 uvicorn 自己 INFO 级别的启动信息也会打印 |
| `--metrics` | 关 | 提供 `GET /metrics`（Prometheus 文本格式，只给管理令牌；也可以设 `CUEMEM_METRICS=1`），见[运行指标](#运行指标) |

每个 `cuemem` 命令都先把进程打开文件数的软上限调到硬上限（最多 65,536）。Qdrant 本地模式每个集合（每个记忆空间一个，有图的两个）一直开着一个文件、启动时全部打开，用户多的服务器请用 Qdrant 服务端（`cuemem migrate-vectors --to URL`，再设 `CUEMEM_VECTOR_STORE__URL`）。`cuemem doctor` 列出集合数与上限。本地模式给数据库、图片与连接留着文件：建新集合会让 `集合数 + 1` 超过软上限减去余量（软上限的十分之一、至少 256 个，但最多一半：`cuemem.store.vector.reserved_files`；软上限 256 时留 128 个，512 到 2,560 时留 256 个）时，要建它的写入被拒绝，回 503，code `capacity`（`VectorStoreFullError`；记忆代理是 OpenAI 格式的 `server_error`，带 `x-should-retry: false`，在转发任何东西之前）；已有的空间照常可用，服务器照样能重启、能删空间；`cuemem doctor` 在同一条线上标红。办法：删掉不用的空间、调高 `ulimit -n`，或改用 Qdrant 服务端。只写 `user: X`、没写 `agent:` 的令牌可以用任意 `agent_id`，每个新的都是一个有自己集合的新空间，所以交给不太可信的调用方的令牌加上 `--agent` 或 `--max-spaces`（见下）。

- **每个空间进行中的会话数。** `CUEMEM_MAX_OPEN_SESSIONS`（正整数，默认 64；写错时 `cuemem serve` 与 `cuemem proxy` 以 1 退出）按记忆空间、各算各的限住 `/api` 的对话会话（`POST /api/sessions`、网页界面、`cuemem chat`）、记忆代理的会话与 `/api/v1` 的 run。到了上限时，开新的对话会话先结束最久没有活动、一句话都还没说的那个；进行中的会话都说过话时 `POST /api/sessions` 回 429，带 `Retry-After: 60`（界面上有说明）。结束一个会话（`POST /api/sessions/{id}/end`）或等闲置的会话被清理。新的代理会话先停放最久没有请求、没有留着重试的写回的那个：它照旧进行中（不抽取），调用方回来时用同一个 ID 接着写，`--idle-minutes` 没有请求之后或停止时抽取一次（每个进程最多停放 4,096 个，`cuemem.api.proxy.PARKED_KEPT`；再多时停放得最多的那个令牌最早停放的那个交给抽取，用管理令牌或不鉴权时是停放得最多的那个用户的；D-077）。内存里的会话都留着写回时代理回 429。超过上限的新 `run_id` 得到 429（code `rate_limited`，type `SessionLimitError`，`MemoryClient` 抛它），会重新打开闲置结束或留下的 run 的 `add` 也是（见上面的 run）；重新打开已经开着的 run 可以，也从不替调用方结束别的 run。本地 SDK 的 `Memory` 不限（`max_open_runs = None`）。
- **停止。** 收到 SIGTERM 时，serve 与 proxy 等进行中的请求最多 20 秒，再重试记忆代理缓冲的写回、结束对话会话与停放的代理会话，等后台抽取最多 30 秒，关掉数据库（做 WAL 检查点），删掉界面的私有临时目录，然后以退出码 143 退出。systemd、`kill`、`docker run --init`、compose 的 `init: true` 与别的守护进程下都这样，自带的镜像里也是（`docker stop` 之后以前是 0）；收尾时再来一次 SIGTERM 立即结束，只有自带的镜像不加 `--init` 时例外：那里 cuemem 是 1 号进程，内核忽略这次 SIGTERM，只有 `docker stop` 到时发出的 SIGKILL 才提前结束收尾。docker-compose 给这些留了 90 秒（`stop_grace_period: 90s`）；单独 `docker run` 时加 `--stop-timeout 90`：Docker 默认的 10 秒会在收尾中途杀掉服务，缓冲的写回就丢了。
- **存活与就绪。** `GET /api/health`（serve）与 `GET /health`（proxy）只说明进程活着；它们是 async 的，40 个工作线程都忙时也回答。里面也看得到记忆代理留着的写回（D-077）：代理的 `/health` 有 `write_backs_waiting`（留在内存里等着重试的写回，各个进行中的会话合计）与 `write_backs_dropped`（进程启动以来丢掉的），挂着代理时 `/api/health` 在 `proxy` 这个对象里带着同样两个数与 `open_runs`。重启之前先看 `write_backs_waiting` 是不是 0：正常停止时每条留着的写回再试一次，还写不进去就丢掉、记一条警告。`GET /api/ready`（serve）与 `GET /ready`（proxy）都不要令牌，回 200 `{"ok": true}`，或者 503 `{"ok": false, "failing": [...]}` 带 `Retry-After: 5`，只写出问题的部件：`vector_store`（用 Qdrant 服务端时，另一个超时 2 秒的客户端 `get_collections`；本地模式总是就绪）与 `worker`（后台巩固的线程退出了）。它们不查数据库与磁盘（`cuemem doctor` 查）。负载均衡与容器的健康检查指向就绪的接口；Docker 镜像的 `HEALTHCHECK` 就是这样，并且不走 `HTTP_PROXY`。
- **日志。** serve、proxy 与 `cuemem mcp` 每条记录在 stderr 上写一行：`YYYY-MM-DD HH:MM:SS,mmm LEVEL logger 名字: 消息`，有调用栈时接着是普通的调用栈，装没装 `/mcp` 都一样（所以 `docker compose logs | grep APIConnectionError` 找得到）。级别用 `CUEMEM_LOG_LEVEL`（DEBUG、INFO、WARNING、ERROR 或 CRITICAL，不分大小写；默认 WARNING；别的值以退出码 2 退出）；它从进程的环境变量读，Docker 的 `env_file` 与 compose 的 `environment` 传得进去，本地的 `.env` 文件不行。serve 不加 `--access-log` 时不记请求；proxy 不加 `--no-access-log` 时每个请求记一行。uvicorn 的启动信息与访问日志也走同一个处理器（D-077）：同样的格式，写在 stderr 上，logger 是 `uvicorn.error` 与 `uvicorn.access`（访问日志以前是 uvicorn 自己的格式、写在 stdout 上、没有时间）；访问日志一行的末尾只有状态码（`... 404`，没有原因短语），`cuemem proxy --no-access-log` 不再打印 INFO 级别的启动信息，与不加 `--access-log` 的 serve 相同。
- **磁盘满了。** 磁盘满了或只读时服务照样回答：向量缓存、LLM 回答缓存或用量账本写不进去时在 `cuemem.store.files` 记一条警告、跳过，直到又写得进去；付费的调用先记账、再缓存回答。评测仍然严格，照样出错。缓存留着每个新问题的向量与回答（1,024 维向量时每个不同的问题约 6–7 KB）；只有 `CUEMEM_TRACES_RETENTION_DAYS` 清查询向量。trace 也在长：不在别的 trace 里做的每次检索写一行 trace，里面是提问的全文（D-077 起恰好一行，控制器选的 L0 被抬到 L1 时也是），所以经记忆代理使用时，trace 目录大约按用户消息的大小增长，直到设了 `CUEMEM_TRACES_RETENTION_DAYS`；缺省一直留着。`cuemem doctor` 写出 trace 的大小与最早那个按天的文件的日期，没设保留期限而 trace 自己超过 100 MiB 时那一行标黄。

### 鉴权与限定作用域的令牌

- 没有配任何令牌时不鉴权，只能监听没有对外的本机地址：监听非本机地址又没有令牌时拒绝启动，除非加 `--insecure-no-auth`；监听本机地址、`CUEMEM_ALLOWED_HOSTS` 却列了不只指本机的主机名或 `*` 时（经反向代理对外；只指本机的项是 127.x、::1、localhost 与 *.localhost，可带端口或方括号）也一样。加了 `--insecure-no-auth` 又监听非本机地址时，Host 只能是 IP 地址、localhost、监听的主机名或 `CUEMEM_ALLOWED_HOSTS` 里的名字；监听本机地址时，不管有没有令牌，只能是 127.0.0.1、localhost、[::1]、监听地址或 `CUEMEM_ALLOWED_HOSTS` 里的名字（否则 400，防 DNS 重绑定；列表里有 `*` 时不查 Host）。
- 监听非本机地址、以及像上面那样在反向代理后面监听本机地址时，每个令牌至少 16 个字符（`cuemem.api.auth.MIN_TOKEN_CHARS`）：管理令牌与直接写出的 `token:` 都算，每个 Docker 容器也是。更短的让 `cuemem serve` 与 `cuemem proxy` 在打开记忆系统之前以退出码 2 退出，说明里写着是哪一项、从不打印令牌本身，除非加 `--insecure-weak-token`（compose 里加进 `command:`）。`--insecure-no-auth` 也跳过这项检查：设了令牌时服务带着这个短令牌启动，请求仍要带它；监听非本机地址时与那里任何设了令牌的监听一样不查 Host，监听本机地址时照上面查 Host。用 `openssl rand -hex 32` 生成令牌。`sha256:` 的条目量不出长度，不查。
- 服务说的是明文 HTTP。设了令牌又监听非本机地址（或 `CUEMEM_ALLOWED_HOSTS` 让本机地址对外）时，启动时提示令牌（也是界面的密码）与记忆都不加密地经过网络；可信网络之外要在前面放 TLS 反向代理，见[公网部署](deployment.md#公网部署)。CueMem 不限制登录与令牌出错的次数，在反向代理里做。
- `CUEMEM_API_TOKEN` 是管理令牌，请求带 `Authorization: Bearer <令牌>`。`GET /api/health` 与 `GET /api/ready` 不要令牌。`/api` 与 `/api/v1` 在读请求体之前就认令牌，没认上的请求不论请求体是什么都回 401。
- 限定作用域的令牌（`CUEMEM_API_KEYS_FILE` 是 YAML 文件的路径，`CUEMEM_API_KEYS` 是同样内容的 YAML 或 JSON 文本，只能设一个）给每个令牌列出它能访问的用户与 Agent：

  ```yaml
  keys:
    - name: alice-app                 # 也是这个令牌在界面里登录的用户名
      sha256: <64 位十六进制>          # printf %s "$TOKEN" | sha256sum（或者 token: <令牌本身>）
      scopes:
        - {user: alice}               # alice 的全部记忆：不带 Agent 的，与在任何 Agent 下的
    - name: shop-backend
      sha256: <64 位十六进制>
      scopes:
        - {user: "*", agent: shop}    # 每个用户在 Agent shop 下的记忆（shop/<用户>）
        - {agent: shop}               # shop 自己的记忆（agent/shop）
    - name: alice-app-limited         # 可选的按令牌上限（六项都可以不写）
      sha256: <64 位十六进制>
      scopes: [{user: alice}]
      rate_per_minute: 60             # 每分钟 POST、PUT、DELETE 的请求数
      models: [qwen3.8-flash]         # 这个令牌经记忆代理能用的模型
      max_output_tokens: 2000         # 这个令牌经记忆代理的输出上限
      max_concurrent: 4               # 同时在处理的请求数（缺省 8）
      max_spaces: 3                   # 这个令牌最多有几个记忆空间（缺省不限）
      max_daily_tokens: 2000000       # 经记忆代理一天最多用多少 token（缺省不限）
  ```

  值是一个 ID 或 ID 的列表；`*` 是任何 ID，`acme:*` 是前缀。`{agent: A}` 只是 Agent A 自己的记忆。`agent/x` 一律算 Agent x 自己的记忆，所以限定作用域的令牌用不了名字就叫 `agent` 的 Agent。不是由 user_id、agent_id 得来的空间（评测空间、名字里有两个以上的 `/`）只有管理令牌能访问；`{user: "*"}` 包括 `shop-demo` 这类普通名字的空间。`{user: alice}` 也接受任意的 Agent ID，每个新的 `agent_id` 都是一个有自己向量集合的新空间（本地模式下一直开着一个文件）；交给不太可信的调用方的令牌写上 `agent` 或 `max_spaces`。未知字段报错；启动时文件写错，`cuemem serve` 与 `cuemem proxy` 打印 `错误：…`、退出 1。令牌只按 sha256 摘要做常数时间比较，与每个令牌都比一遍。
- **改令牌不用重启**。`cuemem serve` 与 `cuemem proxy` 运行期间重新读入 `CUEMEM_API_KEYS_FILE` 的文件（最多每秒看一次；改动约一秒内生效，不用重启）。写在 `CUEMEM_API_KEYS` 里的与 `CUEMEM_API_TOKEN` 仍只在启动时读一次。下面这些时候不换，原来的令牌照旧有效，日志里记一条只写令牌名字的警告：文件不在了、读不出或写错了；没设 `CUEMEM_API_TOKEN` 时文件里一个令牌都不剩（重新读入从不关掉鉴权）；文件里有短于 16 个字符的明文令牌、而服务器在这种部署下会拒绝用它们启动。按令牌的限速按名字记，重新读入不清零。用吊销了的令牌登录的界面会话什么都不能再用；换了令牌（同一个名字换了 sha256，包括 `cuemem keys revoke NAME` 之后又 `cuemem keys add NAME`）时，用这个名字登录的界面会话全部退出；只改作用域或限额不让人退出。假定服务器只有一个进程（serve 与 proxy 都这样启动 uvicorn）；不处理 SIGHUP。
- **`cuemem keys`** 修改这个文件，不用手工算摘要：

  ```bash
  TOKEN=$(cuemem keys add alice-app --user alice)      # 新令牌只打印这一次，只打到标准输出
  cuemem keys add shop-backend --user '*' --agent shop  # 一个作用域：shop 这个 Agent 下的每个用户
  cuemem keys add shop-self --agent shop                # shop 自己的记忆
  cuemem keys add capped --user bob --rate-per-minute 60 --models qwen3.8-flash --max-output-tokens 2000 --max-concurrent 4
  cuemem keys add bob-app --user bob --max-spaces 5           # 最多 5 个空间（bob 在任何 Agent 下的）
  cuemem keys list                                      # 名字、作用域与限额；从不显示令牌与摘要
  cuemem keys revoke alice-app                          # 运行中的 serve/proxy 约一秒内不再认它
  ```

  这几个命令改 `--file` 或 `CUEMEM_API_KEYS_FILE`（数据目录的 `.env` 里设的也算）指的文件，保留注释，只存 sha256（加引号），原子地重写、权限 0600，并打印文件的绝对路径。`keys add` 在文件不在时新建（它所在的目录要已经存在，否则以 1 退出、不打印令牌）。运行中的服务只有在启动时用 `CUEMEM_API_KEYS_FILE` 指向新建的文件，才会读它（在 Docker 里是容器里的路径），所以要带上这个设置启动或重启它们；服务已经在看的文件，改动约一秒内生效。每次 `keys add` 写一个作用域：`--user` 的值，给了 `--agent` 时连同它的值；只给 `--agent` 是这个 Agent 自己的记忆；`--user`、`--agent` 与 `--models` 都可以重复。`keys add` 给了 `--user`、既没给 `--agent` 也没给 `--max-spaces` 时，在标准错误上提醒这个令牌可以用任意 Agent ID。令牌写在 `CUEMEM_API_KEYS` 里时它们拒绝（`keys list` 照样列出）。`keys:` 写成流式（`keys: [...]`，空的 `keys: []` 除外）的文件不动，`keys add` 改为打印要贴进去的那一项与令牌、以 1 退出，这一项贴进 `keys:` 之前这个令牌不能用。`keys revoke` 只删这一项的几行；这一项与别的内容写在同一行、或者它的 `-` 单独一行时拒绝，并写明要手工删哪几行。吊销最后一个令牌时写成 `keys: []`，并提醒没有 `CUEMEM_API_TOKEN` 时运行中的服务在停掉之前仍认原来的令牌。之后的 `keys add` 把 `keys: []` 改回一项一行的写法，接着加。手工的做法照旧可用：`printf %s "$TOKEN" | sha256sum`，写一项 `sha256:`。
- **作用域管的是能访问谁的记忆，不是能花多少。** 任何有效的令牌都能让服务器调用运营者的模型供应商：`/v1/chat/completions` 与 `/v1/responses`（带不带 user 都行；`model`、`n`、`max_tokens` 与 `enable_thinking` 这类开关原样转发）、`/v1/embeddings`（最多 2,048 条）、`/api` 的对话、`POST /api/v1/answer`、`/mcp`，以及每一次写入（之后的抽取每写入一个字节约向上游发 2 个字符）。只把令牌给你愿意让它花这笔钱的人，在供应商那里设花费上限，在反向代理里按 `Authorization` 头限流（例如 nginx 的 `limit_req_zone $http_authorization ...`），调小 `CUEMEM_MAX_BODY_BYTES` 限住一次写入的花费。记忆代理转发的补全有计量，只有写了 `max_daily_tokens`（见下）的令牌有上限：`cuemem usage` 把它们列在 `proxy` 与 `proxy-unmetered` 两个角色下（见[记忆代理](#记忆代理v1)的"花费"）。
- **可选的按令牌上限**（正整数或非空的列表；不写时什么都不变，转发的请求体逐字节相同）：
  - `rate_per_minute`：在 `/api`、`/api/v1`、`/v1` 与 `/mcp` 上每分钟最多这么多个除 GET、HEAD、OPTIONS 之外的请求（POST、PUT、DELETE）；经 POST 的检索与回答、`/v1/embeddings` 与每次 MCP 调用（Streamable HTTP 用 POST）也算，GET 请求不算。做法是容量为这个数、每秒补 `rate_per_minute / 60` 个的令牌桶。超过时 429，带 `Retry-After`（等到下一个名额的秒数）；`/api/v1` 下 code 是 `rate_limited`，`/api` 下是中文的 `{"detail"}`，`/v1` 与 `/mcp` 下是 `{"detail": "Too many requests for this access key: ..."}`。
  - `models`：记忆代理（`/v1/chat/completions`，含流式，与 `/v1/responses`）在检索、开会话与转发之前拒绝别的模型，回 OpenAI 格式的 403（type `permission_error`，param `model`，code `forbidden`）。列出的别名只放行这个别名与它在目录里的设置：`models: [deepseek-flash]` 不放行 `deepseek-flash-thinking`；列出的模型 ID 本身不是别名时，放行这个 ID 的每个别名。这种令牌的请求里目录的 `extra_body` 盖过调用方给的，便宜的模型不能借开关变成思考模式。`/v1/embeddings` 不受 `models` 管。
  - `max_output_tokens`：记忆代理把 `max_tokens` 与 `max_completion_tokens` 截到这个数，并且总按模型目录里这个模型的写法（`max_tokens_param`；除了 OpenAI 预设的模型都是 `max_tokens`）写上一份：两个都没给时是这个数，给 DeepSeek、通义的模型只发 `max_completion_tokens` 时也转发截过的 `max_tokens`；`n` 不是 1 时 400（param `n`）。只写它管不住调用方的开关（`enable_thinking`、`thinking` 原样转发），要固定它们得写 `models`。
  - `max_concurrent`：在 `/api`、`/api/v1`、`/v1` 与 `/mcp` 上同时在处理的请求（任何方法）最多这么多个。不写时是 `CUEMEM_MAX_CONCURRENT_PER_KEY`（缺省 8），见下。
  - `max_spaces`：令牌作用域里最多这么多个记忆空间。已经有这么多个时，要建新空间的写入得到 429 `rate_limited`（说明里写着上限；写进已有的空间照常）：`/api/v1` 的 add、runs、consolidate 与 import；`/api` 的开会话、导入与巩固；记忆代理（OpenAI 格式的 `rate_limit_error`，带 `x-should-retry: false`，在检索与转发之前）；MCP 的 `remember`（工具出错）。管理令牌与不鉴权时不限。同时来的几个都要建空间的请求可能多出一两个。用 `cuemem keys add --max-spaces N` 设，`keys list` 列出它。
  - `max_daily_tokens`（D-077）：这个令牌经记忆代理一天的 token 预算。它经 `/v1/chat/completions` 与 `/v1/responses` 转发的调用，上游报的输入加输出的 token 数按（令牌的名字，服务器本地的日期）累计（与 `cuemem usage --today` 同一个"今天"）；当天的合计到了预算之后，下一个请求在检索、开会话与转发之前得到 OpenAI 格式的 429（type `rate_limit_error`，code `budget_exceeded`，`Retry-After` 是到本地零点的秒数，`x-should-retry: false`）。数的是 token 不是钱（目录里的标价币种不一，还有错峰系数）。请求开始之前查，所以已经在路上的请求（最多 `max_concurrent` 个）还会让它超出一些。累计的数记在用量账本里（`key_usage` 表：令牌的名字、日期、token 数与调用次数，有预算的令牌第一次计量时才建；`usage` 表不变），所以重启之后还在，写同一个账本文件的几个进程合计（同一个数据目录上的 `cuemem serve` 与 `cuemem proxy`；一个数据库只让一个进程打开，要设了 `CUEMEM_ALLOW_SHARED_DB=1` 才会有这种情形）；账本写不进去时只按这个进程自己记的数拦，重启就没了。这种令牌的流式 chat completion 由代理加上 `stream_options: {"include_usage": true}`（不然数不了），上游多发的那个只有用量的块不转给没要用量的调用方，所以不收 `stream_options` 的供应商对这种令牌回它自己的 400。上游没报用量的 200 只数次数（unmetered），只有一种例外：调用方在上游报用量之前停下的流按估计数记（转发的请求与已经收到的回答里的文字，不是 ASCII 的字符一个算 1 个 token，别的 3 个字符算 1 个，一张 data URL 的图片算 1,000 个；偏高偏低都有），仍然算一次 unmetered。管不到的：`/v1/embeddings`、`/api`、`/api/v1`、`/mcp`，以及这个令牌写进去的内容之后抽取、向量化的花费。用 `cuemem keys add --max-daily-tokens N` 设置；有令牌写了它时 `keys list` 多出一列，`cuemem usage --by-key` 列出每个有预算的令牌今天的 token 数、调用次数与没计量的次数。没写这一项的令牌、管理令牌与不鉴权的模式不计数，转发的字节与账本文件都不变。
  - 管不到的：界面的会话（agent 角色的模型，`max_tokens` 1200）、一次写入的大小（只由 `CUEMEM_MAX_BODY_BYTES` 管）、调用方加的供应商字段（`enable_search` 等）。转发的补全记进了用量账本（D-076），令牌可以写每日的 token 预算（`max_daily_tokens`，D-077）；按钱算的预算没有做。
- **每个令牌同时处理的请求**。配了令牌时，每个限定作用域的令牌在 `/api/`、`/api/v1`、`/v1` 与 `/mcp` 上同时在处理的请求（任何方法）最多 8 个（`CUEMEM_MAX_CONCURRENT_PER_KEY`，正整数，或者令牌自己的 `max_concurrent`；这个变量写错时 `cuemem serve` 与 `cuemem proxy` 以 1 退出）。超过时回 429，带 `Retry-After: 1`：`/api/v1` 下 code 是 `rate_limited`，`/api` 下是中文的 `{"detail": "这个访问令牌同时在处理的请求太多：最多 N 个（环境变量 CUEMEM_MAX_CONCURRENT_PER_KEY，或令牌的 max_concurrent），请稍后重试"}`，`/api/v1`、`/v1` 与 `/mcp` 下的说明是 "Too many concurrent requests for this access key: at most N at once (set with CUEMEM_MAX_CONCURRENT_PER_KEY or the key's max_concurrent); retry shortly."。管理令牌与不鉴权的演示不限。服务器用 40 个线程跑同步的接口，几个限定作用域的令牌加起来仍能占满（每个 8 个时五个就够）；很多令牌共用一台服务器时可以调低。
- 令牌在作用域之外时：请求点名了用户、Agent 或空间（包括 `filters` 里的用户、`POST /api/sessions` 的缺省空间与导入的目标空间）回 **403**；按 ID 找的记忆与会话回 **404**（history 是 `[]`），与不存在的一样。`/api/spaces` 与 `/api/v1/spaces` 只列出这个令牌的空间。限定作用域的令牌 `POST /api/v1/reset` 只删它作用域里的空间（通配的租户令牌会清空整个租户）。
- 界面先要求登录：密码是令牌。限定作用域的令牌用它的名字做用户名；管理令牌的用户名任意。经界面发送的文件必须是经界面上传的：指向服务器上别的文件的路径一律拒绝。
- `/api/`、`/v1/`、`/gradio_api/`、`/mcp`、`/login` 与 `/config` 不接受别的网站发来的浏览器请求（403，`Origin: null` 也是；同源与不带 Origin 的请求照常），带着这样的 `Origin` 请求界面首页 `/` 的也是（`/config` 与 `/` 带着登录的令牌名字；在地址栏打开、点链接跳过来时不带 `Origin`，照常）。`/logout` 没法按 `Origin` 查（`<img>` 与页面跳转不带它）：带 `Sec-Fetch-Site: cross-site` 的 `/logout` 回 403，同源的登出与不发这个头的客户端（旧浏览器、curl）照常；`CUEMEM_ALLOWED_HOSTS` 里有 `*` 时不查。监听本机地址时只接受 Host 为 127.0.0.1、localhost、[::1] 与监听地址本身的请求；加了 `--insecure-no-auth` 又监听非本机地址时，接受任何 IP 地址、localhost 与监听的主机名。别的回 400；别的主机名（反向代理的、`nas.local`、别的容器用的 compose 服务名）写进 `CUEMEM_ALLOWED_HOSTS`。设了令牌又监听非本机地址时不查 Host。
- `/mcp` 上的 MCP 用同样的令牌与作用域（见下）；stdio 的 `cuemem mcp` 不经过 HTTP，没有令牌。

### 请求的大小上限

`cuemem serve` 与 `cuemem proxy` 在读请求体之前查上限：

| 路径 | 上限 | 用什么设 |
|---|---|---|
| `/api/spaces/import`、`/api/v1/import` | 1 GiB（管理令牌或不鉴权时）；限定作用域的令牌按 `CUEMEM_MAX_BODY_BYTES` | `CUEMEM_MAX_IMPORT_BYTES` |
| `/api/…`、`/v1/…`、`/gradio_api/upload` | 64 MiB | `CUEMEM_MAX_BODY_BYTES` |
| 别的路径（界面的登录与事件接口、`/mcp`） | 8 MiB | 固定 |

- 超过时回 413（`/api/v1` 下 code 是 `payload_too_large`）；限定作用域的令牌导入时，说明里写着更大的导入要用管理令牌。两个变量都是正整数的字节数（`67108864`，不是 `64MB`）；写成别的时 serve 与 proxy 打印 `错误：…`、退出 1。
- 解析出来的 JSON 约是请求体的 24 倍，所以一个限定作用域的令牌同时在处理的请求体加起来也不超过 `CUEMEM_MAX_BODY_BYTES`：超过时 429、带 `Retry-After: 1`（`/api/v1` 下 code 是 `rate_limited`；`MemoryClient` 抛 `retry_after="1"` 的 `MemoryAPIError`，OpenAI SDK 会自己重试）。一个令牌因此最多占约 25 倍的上限（缺省约 1.6 GB）。好几个令牌一起来、界面的事件接口不按令牌算：按这个给服务器留内存，或者调小 `CUEMEM_MAX_BODY_BYTES`。管理令牌与不鉴权的部署没有这个总量。
- 像素超过 Pillow 的 `Image.MAX_IMAGE_PIXELS`（缺省 89,478,485）的图片拒绝：`/api/v1` 400，`/api` 409（对话在召回、调用模型之前先查每张上传的图），记忆代理带着这样的图片的写回只丢这一条。1,600 万像素以上的解码最多同时 2 个。
- 图片只收 JPEG、PNG、WEBP、GIF、BMP 与 TIFF（手机拍的 MPO 算 JPEG）。别的格式（AVIF、XBM、ICO……）与不是图片的文件在任何解码器运行之前就拒绝：`/api/v1` 400，message 是 `Not a valid image (accepted formats: JPEG, PNG, WEBP, GIF, BMP, TIFF).`（以前是 500），`/api` 409，SDK 报 ValueError（以前是 `PIL.UnidentifiedImageError`），带着这样附件的导入整个失败。记忆代理与 MCP 带着这样的图片的写回只丢这一条。已经存下的别的格式的图照常可用。

### `/api/v1`：记忆接口

SDK 的每个方法一个接口。请求体与查询参数的名字、缺省值与 SDK 的关键字参数相同，响应就是 `Memory` 的返回值。

| 接口 | SDK 方法 |
|---|---|
| `POST /api/v1/memories`，`{messages, user_id, agent_id, run_id, metadata, expiration_date, timestamp, infer, wait}`，可选的请求头 `Idempotency-Key` | `add`（这个头就是 `idempotency_key`：24 小时内重发回 200，`status` 是 `duplicate` 或 `forgotten`，`"replayed": true`；同一个键用于不同的请求回 409 `conflict`，type `IdempotencyConflictError`；键写错回 400）。会重新打开闲置结束或留下的 run、而这个空间已经有 `CUEMEM_MAX_OPEN_SESSIONS` 个进行中的 run 时（type `SessionLimitError`，`Retry-After: 60`；什么都不写；有 run 结束之后重试），或者要建超过令牌 `max_spaces` 的空间时，回 429 `rate_limited` |
| `POST /api/v1/memories/search`，`{query, user_id, agent_id, run_id, limit, mode, at, router, lam, filters, top_k, min_level, show_expired}` | `search` |
| `GET /api/v1/memories?user_id&agent_id&run_id&include_superseded&valid_at&known_at&limit&top_k&show_expired&filters=<JSON>` | `get_all` |
| `GET /api/v1/memories/{id}` | `get`（不存在时 404） |
| `PUT /api/v1/memories/{id}`，`{text, metadata}`（或用 `data` 代替 `text`） | `update` |
| `GET /api/v1/memories/{id}/history` | `history` |
| `DELETE /api/v1/memories/{id}?dry_run=` | `delete` |
| `DELETE /api/v1/memories?user_id&agent_id&run_id&dry_run` | `delete_all`（`dry_run=true` 要与 `run_id` 一起，否则 400） |
| `POST /api/v1/memories/batch-delete`，`{memory_ids, dry_run}` | `delete_many`，返回 `BatchForgetResult` 或 `BatchDryRunResult`（operationId `delete_many`；超过 100 个 ID 时 400；限定作用域的令牌作用域之外的 ID 与不认识的一样列在 `missing` 里；`rate_per_minute` 算一次写入，预演也算）。`MemoryClient.batch_delete` 也用它 |
| `GET /api/v1/media/{id}` | `media`：图片原文件，带它的 Content-Type（别的 ID、或超出令牌作用域时 404） |
| `POST /api/v1/reset` | `reset`（限定作用域的令牌只删它的空间，message 是 "All memories in this key's scope deleted"） |
| `POST /api/v1/context`，`{query, user_id, agent_id, at, mode, router, lam, min_level, wrap, max_chars, exclude_run_id}` | `context`，返回 `ContextResult`（带 `truncated`）；作用域之外 403，没有 `user_id` 也没有 `agent_id` 时 400，写错的值 422；不调用模型 |
| `POST /api/v1/answer`，`{question, user_id, agent_id, mode, at, router, lam}` | `answer` |
| `GET /api/v1/profile?user_id&agent_id` | `profile`，返回 `{"profile": ...}` |
| `GET /api/v1/status?user_id&agent_id` | `status` |
| `POST /api/v1/runs`，`{run_id, user_id, agent_id}` | `open_run`，返回 `{"run_id": ...}`；这个空间已经有 `CUEMEM_MAX_OPEN_SESSIONS` 个进行中的 run 时 429（type `SessionLimitError`，`Retry-After: 60`） |
| `POST /api/v1/runs/end`，`{run_id, user_id, agent_id, wait}` | `end_run` |
| `POST /api/v1/consolidate`，`{user_id, agent_id, rebuild}` | `consolidate` |
| `POST /api/v1/wait`，可选 `{user_id, agent_id, timeout}` | `wait`，返回 `{"ok": true}`。给了 ID 时令牌要管得着（否则 403）；不给时管理令牌等全部，限定作用域的令牌只等它能访问的空间。服务端最多等 300 秒，之后 504 `timeout`（type `TimeoutError`，`MemoryClient` 抛 TimeoutError）。等的时候不占服务器的线程：每 0.25 秒看一次，所以最多在抽取做完之后 0.25 秒返回。客户端断开时，服务端 0.25 秒内不再等，放开这个令牌的并发名额（`max_concurrent`） |
| `GET /api/v1/export?user_id&agent_id&derived=` | `export`（没有这个空间时 404）。响应体边读边写（分块，没有 `Content-Length`），字节与以前相同；服务器同一时间约只留一张图的原始字节。写出第一个字节之后出错时响应体被截断（`MemoryClient` 这时报 JSON 解析出错），中途被遗忘的图片不写进去 |
| `POST /api/v1/import`，`{data, user_id, agent_id, wait, format}` | `load`；`format` 是 `cuemem`（缺省）或 `mem0`，`mem0` 时 `data` 可以是 JSON 数组。Mem0 的导出在查作用域之前先换算：作用域是别的用户的令牌 403，混着几个用户又没给 `user_id` 时 400；报告带 `skipped` |
| `GET /api/v1/spaces` | `spaces` |

`messages` 里的图片只收 data URL：本地路径与 `file://` 回 400，服务器不读自己磁盘上的文件。`at`（search、context、answer）与 `known_at`（`GET /memories`）用 SDK 的解析读（见上面的 `search`）：请求体里收文本或数字，查询参数收文本；写错时 400（以前是 Pydantic 的 422），`"20300101"` 现在是 2030-01-01（以前读成 Unix 秒数）。

`/api/v1` 的出错都是 `{"error": {"code", "type", "message"}}` 这个形状（`V1ErrorBody`）。`type` 是 SDK 抛出的异常（`KeyError`、`ValueError`、`TypeError`、`cuemem.errors` 里的类型，或供应商异常的类名），向量接口的出错另带 `upstream_status`。`/api/v1` 下的 401、413、422、500、找不到接口、别的网站的浏览器请求与 Host 不对也是这个形状（401 的 message 是 `/api` 的中文说明）；别的路径的 500 仍是纯文本。

| 状态码 | `code` | 什么时候 |
|---|---|---|
| 400 | `invalid_request` | ValueError 或 TypeError：没给 user_id 与 agent_id、filters 写错、`limit` 小于 1、图片给了路径、太大、格式不收或不是图片，导出文件不对……；不接受的 Host（说明里写着 `CUEMEM_ALLOWED_HOSTS`） |
| 401 | `unauthorized` | 没带令牌或令牌不对 |
| 402 | `no_balance` | 模型供应商的账户余额不足 |
| 403 | `forbidden` | 超出令牌的作用域；别的网站发来的浏览器请求 |
| 404 | `not_found` | 记忆 ID 不存在、导出的空间不存在、别的租户的 ID、找不到接口 |
| 409 | `conflict` | `ConcurrentWriteError`（什么都没写，可以重试）；`IdempotencyConflictError`（`Idempotency-Key` 用在了另一次不同的 add 上） |
| 413 | `payload_too_large` | 请求体超过上限 |
| 422 | `invalid_request` 或 `content_filtered` | 请求体不合格式（type 是 `ValueError`）；供应商的内容审核拒绝了这次请求 |
| 429 | `rate_limited` | 重试之后仍被限流、限定作用域的令牌同时在处理的请求体超过上限、用完了令牌的 `rate_per_minute`，或者令牌已经有 `max_concurrent` 个请求在处理；带 `Retry-After`。还有超过 `CUEMEM_MAX_OPEN_SESSIONS` 的新 run，或会重新打开 run 的 `add`（type `SessionLimitError`，`Retry-After: 60`），以及要建超过令牌 `max_spaces` 的空间的写入 |
| 502 | `upstream_error` | 其余供应商出错（5xx、连不上、鉴权失败）与 CueMem 的其他出错 |
| 503 | `unavailable` | 供应商暂时不可用，带 `Retry-After` |
| 503 | `vector_store_unavailable` | Qdrant 服务端连不上或回了 502、503、504；`Retry-After: 5`（只在用 Qdrant 服务端时） |
| 503 | `capacity` | 本地模式快到打开文件数的上限，没有余量给新的空间建集合（type `VectorStoreFullError`，`MemoryClient` 抛它）；已有的空间照常可用 |
| 504 | `timeout` | 供应商超时；`POST /api/v1/wait` 等过了上限（type `TimeoutError`） |
| 504 | `vector_store_timeout` | Qdrant 服务端迟迟没有回应 |
| 500 | `internal_error` | 服务端出了意料之外的错（是 bug），调用栈在服务端的日志里。`type` 是 null，message 从不带异常的细节 |
| （没有） | `unreachable`、`timeout`、`disconnected`、`transport` | 没有拿到响应时 `MemoryClient` 在客户端一侧给的代码（`status` 是 None；见上面的 `sent`）。客户端的 `timeout` 与 504 的代码同名，用 `status` 区分 |

`/openapi.json`（与 `/docs`）给 `/api/v1` 的每个响应一个有名字的结构（按 `type` 区分的 `FactItem`、`ExcerptItem`、`ImageItem`，`SearchResult`，`AddResult`，`ForgetResult` 或 `DryRunResult`，`BatchForgetResult` 或 `BatchDryRunResult`，`StatusResult`，`ContextResult`，`ExportDocument`……），每个出错状态都写成 `V1ErrorBody`，包括 500。22 个 operationId 就是 SDK 的方法名（`add`、`get_all`、`search`、`context`、`delete_many`……）：按 D-072 之前的快照生成的客户端要重新生成，方法名会变。`GET /api/v1/media/{id}` 写明 `image/jpeg`、`image/png`、`image/webp`、`image/gif`、`image/bmp`、`image/tiff`、`image/mpo` 与 `application/octet-stream`。`/api/v1` 那部分的快照提交在 [`docs/openapi-v1.json`](openapi-v1.json)；用 `uv run python scripts/openapi_v1.py` 重新生成（`--check` 在它过期时退出码 1，测试会跑它）。没有手写的 TypeScript 客户端；生成类型、用它调用接口：

```bash
npx openapi-typescript docs/openapi-v1.json -o cuemem.d.ts   # 再用 openapi-fetch，带 Authorization: Bearer <令牌>
```

示例（令牌是 `CUEMEM_API_TOKEN` 或限定作用域的令牌）：

```bash
export CUEMEM=http://127.0.0.1:7860/api/v1 TOKEN=...
curl -s -X POST $CUEMEM/memories -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"I moved to Berlin"}],"user_id":"alice","metadata":{"source":"crm"},"wait":true}'
curl -s -X POST $CUEMEM/memories/search -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query":"Where do I live?","user_id":"alice","filters":{"source":"crm"},"top_k":5}'
curl -s -G $CUEMEM/memories -H "Authorization: Bearer $TOKEN" \
  --data-urlencode user_id=alice --data-urlencode 'filters={"source":"crm"}'
curl -s $CUEMEM/memories/<id> -H "Authorization: Bearer $TOKEN"
curl -s -X PUT $CUEMEM/memories/<id> -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"text":"I live in Munich"}'
curl -s $CUEMEM/memories/<id>/history -H "Authorization: Bearer $TOKEN"
curl -s "$CUEMEM/status?user_id=alice" -H "Authorization: Bearer $TOKEN"
curl -s -X DELETE "$CUEMEM/memories/<id>?dry_run=true" -H "Authorization: Bearer $TOKEN"
curl -s -X DELETE "$CUEMEM/memories/<id>" -H "Authorization: Bearer $TOKEN"
curl -s -X DELETE "$CUEMEM/memories?user_id=alice" -H "Authorization: Bearer $TOKEN"
curl -s -X POST $CUEMEM/memories/batch-delete -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"memory_ids":["<id>","<id>"],"dry_run":true}'
curl -s -X POST $CUEMEM/memories -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -H "Idempotency-Key: 6f1c2b9e-3d4a-4e8b-9a51-2f7d0c8e1b34" -d '{"messages":"I moved to Berlin","user_id":"alice"}'
curl -s -H "Authorization: Bearer $CUEMEM_API_TOKEN" -X POST http://127.0.0.1:7860/api/v1/context \
  -d '{"query":"Where do I work?","user_id":"alice"}' -H 'content-type: application/json'
```

### `/api`：会话、对话与记忆浏览

这些接口用原始的空间 ID（`alice`、`shop/alice`；"/" 也可以写成 `%2F`），出错时回 `{"detail": 中文说明}`。

| 接口 | 做什么 |
|---|---|
| `GET /` | 没有界面时（没装 `ui` 这个可选依赖，或加了 `--no-ui`）：200，一页 JSON 的入口，`{"name": "cuemem", "version", "ui": false, "ui_hint", "docs", "health", "ready", "memory_api"}`，挂着记忆代理时多 `"openai_proxy"`，提供 `/mcp` 时多 `"mcp"`；路径带着 root path。不要令牌，只有版本号（没有构建号），不在 OpenAPI 里。D-077 之前是 404。有界面时 `/` 仍是 Gradio 的页面 |
| `GET /api/health` | `{"ok", "version", "open_sessions"}`，挂着记忆代理时另有 `"proxy": {"open_runs", "write_backs_waiting", "write_backs_dropped"}`；不要令牌；只说明进程活着 |
| `GET /api/ready` | 就绪：200 `{"ok": true}`，或者 503 `{"ok": false, "failing": ["vector_store" 与/或 "worker"]}` 带 `Retry-After: 5`；不要令牌（见上面的"存活与就绪"） |
| `GET /api/spaces` | 记忆空间（按令牌的作用域筛） |
| `POST /api/sessions`，`{space, at}` | 与 Agent 开始一段会话（缺省空间是 `--space`）；这个空间已经有 `CUEMEM_MAX_OPEN_SESSIONS` 个都说过话的进行中会话时 429，带 `Retry-After: 60` |
| `POST /api/sessions/{session_id}/messages`，表单字段 `text`、`images`（文件）、`mode`、`router`、`lam` | Agent 的一轮：召回、带引用回答、写回；返回回答与它的轨迹 |
| `POST /api/sessions/{session_id}/end?wait=` | 结束会话并交给抽取 |
| `POST /api/spaces/{space}/recall`，`{query, mode, router, lam, at}` | 只召回、不回答；控制器选档（L0 只给画像） |
| `GET /api/spaces/{space}/profile`、`/facts?current_only=&show_expired=`、`/entities?show_expired=`、`/graph?show_expired=`、`/media?show_expired=`、`/media/{media_id}`、`/sessions`、`/status` | 浏览这个空间（`/status` 只列出这个空间的后台出错）。`/facts`、`/entities`、`/graph` 与 `/media` 不给出过期的记忆，除非 `show_expired=true`（`/entities`：只有过期的事实提到的实体）；事实、实体与图片的条目带 `expired` |
| `POST /api/spaces/{space}/forget`，`{session_ids, turn_ids, fact_ids, media_ids, dry_run}` | 遗忘（`dry_run` 时只预演）；删除之后重建出错时带 `warning` |
| `GET /api/spaces/{space}/export?derived=` | 导出，与 `/api/v1` 一样边读边写 |
| `POST /api/spaces/import?space=`，请求体是导出的文件 | 导入（文件不对或格式坏了时 409，包括没有 `space_id`、也没给 `?space` 的） |
| `POST /api/spaces/{space}/consolidate` | 当场执行待处理的抽取 |

闲置 `--idle-minutes`（30）分钟的对话会话会结束、交给抽取；之后再给它发消息回 404 并说明原因，要开新的会话（界面自己会开，并说明原因）。

状态码：会话不存在或已结束、图片不存在、导出不存在的空间时 404；输入不对时 409（包括图片太大）；请求体超过上限时 413；上传的不是图片时 415；`mode`、`router` 写错时 422；到了进行中会话的上限时 429（带 `Retry-After: 60`），超过令牌的 `max_spaces` 时 429；401、403 同上；供应商出错时 429（带 `Retry-After`）、402、503（带 `Retry-After`）、504、422（内容审核）与 502（其余）；Qdrant 服务端连不上或太慢时 503（`Retry-After: 5`）或 504；本地模式没有余量建新空间时 503，带中文说明。

## 记忆代理：`/v1`

`cuemem proxy` 单独运行记忆代理（默认 `http://127.0.0.1:8787/v1`，存活在 `/health`、就绪在 `/ready`，同上面的 `/api/health` 与 `/api/ready`；`/health` 返回 `ok`、`version`、只数内存里的会话、不数停放的 `open_runs`，以及 `write_backs_waiting` 与 `write_backs_dropped`，见"存活与就绪"；`GET /` 返回一页 JSON 的入口，`{"name": "cuemem memory proxy", "version", "base_url", "models", "docs", "health", "ready"}`，不要令牌）；`cuemem serve` 把同样的接口挂在 `/v1`。任何 OpenAI SDK 指过来即可：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8787/v1",
    api_key="<CUEMEM_API_TOKEN、限定作用域的令牌；不鉴权时任意值>",
)
client.chat.completions.create(model="gpt-5.4-mini", messages=[...], user="alice")
```

| `cuemem proxy` 的开关 | 缺省 | 含义 |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8787` | 监听地址 |
| `--user` | 无 | 请求没有点名用户时用的用户（不填时这类请求原样转发、不碰记忆） |
| `--mode` | `auto` | 检索档位：`auto`（控制器）、`l0`、`l1`、`l2` |
| `--idle-minutes` | `30` | 会话空闲多久后结束并抽取；也是启动之后过多久把之前的进程留下的会话交给抽取 |
| `--insecure-no-auth`、`--insecure-weak-token`、`--unknown-model` | | 同 `cuemem serve` |
| `--access-log/--no-access-log` | 开 | 每个请求记一行日志 |
| `--metrics` | 关 | 提供 `GET /metrics`，同 `cuemem serve` |

| 接口 | 做什么 |
|---|---|
| `POST /v1/chat/completions` | 召回，把证据放在最后一句用户消息前面，转发给供应商，写回；流式与非流式 |
| `POST /v1/responses` | Responses API 的一个子集，走同样的路：文字输入（字符串，或 `input_text` / `output_text` 的消息；`developer` 当作 `system`）与用户消息里的图片（`input_image` 的 data URL 或 https 网址；与 `/v1/chat/completions` 一样只存 data URL 的图）、`instructions`、`max_output_tokens`、`temperature`、`top_p`、`user`、`reasoning.effort`（换成 `reasoning_effort` 转发）、`text.verbosity`（换成 `verbosity`）与 `text.format` 的 `json_object` / `json_schema`（换成 `response_format`，所以 `responses.parse` 能用）。`stream: true` 返回 Responses 的事件流（只有文字）：`response.created`、`response.in_progress`、`response.output_item.added`、`response.content_part.added`、`response.output_text.delta`、`response.output_text.done`、`response.content_part.done`、`response.output_item.done`，最后是 `response.completed`（回答被截断或被内容审核拦下时是 `response.incomplete`）；上游中途出错时是 `response.failed`（什么都不写进记忆）；没有 `[DONE]`。`metadata`、`store`、`parallel_tool_calls`、`service_tier`、`prompt_cache_key`、`prompt_cache_retention` 与 `safety_identifier` 接受但不用；`truncation: "auto"` 也接受，但代理从不截断（响应里写 `disabled`，放不下时是上游的 400）。工具、`auto` 与 `none` 之外的 `tool_choice`、`background`、`include`、`stream_options`、`previous_response_id`、`conversation`、`reasoning.summary` 与 `reasoning` 别的键、`text` 别的键与格式、带 `file_id` 或不在用户消息里的 `input_image`、`input_file` 与 function call 的输入回 501（code `not_implemented`），带 `x-should-retry: false`；这些请用 `/v1/chat/completions`。细节见下面的 `/v1/responses` 一条 |
| `POST /v1/embeddings` | 配置里的向量模型（文档向量）：`encoding_format` 是 `float` 或 `base64`，`dimensions` 只能等于模型本来的维度，最多 2,048 条非空的文字输入（token 数组回 400）。调用方的文字不碰记忆、不进向量缓存。一次调用要发给上游的几个请求同时发，最多 `embedding.max_concurrency` 个在途（缺省 2；`openai` 预设是 4）。供应商出错时的状态码与 HTTP 接口相同（429 带 `Retry-After`、402、503、504、502） |
| `GET /v1/models` | 配置里服务端设了供应商 Key（或不需要 Key）的模型别名，与向量模型 |

- **身份**：请求头 `X-CueMem-User` 或请求体的 `user` 字段（请求头优先），可加 `X-CueMem-Agent`；都没有时用 `--user`。限定作用域的令牌要覆盖这个用户与 Agent，否则在检索、开会话与转发之前回 OpenAI 格式的 403（type `permission_error`，code `forbidden`）。没有点名用户的请求原样转发、不碰记忆。`/v1/models` 与 `/v1/embeddings` 任何有效的令牌都能用。形状不对的请求是 400，不是 500（D-077）：`user` 不是字符串，或者用户、Agent 的 ID 超过 256 个字符、有落单的代理项时，在查作用域之前回 400（param `user`；用限定作用域的令牌时，不是字符串的 `user` 仍是 403）；带了用户而 `messages` 不是对象的列表时回 400（param `messages`）；不是对象的内容块原样转发，写记忆时跳过。403 的说明里每个 ID 最多写 80 个字符。没有用户的请求照旧原样转发。
- **不是 ASCII 的用户或 Agent ID** 在这两个请求头里写成 RFC 8187 的 UTF-8 百分号编码，例如张三是 `X-CueMem-User: utf-8''%E5%BC%A0%E4%B8%89`；Node 的客户端（包括 Claude Code）只能这样发，curl 原样发的 UTF-8 也认，记忆代理也可以把 ID 放进请求体的 `user` 字段。`utf-8''` 写错、百分号编码的字节不是 UTF-8，或者 `utf-8''` 与非 ASCII 的值里带控制字符时 400（记忆代理是 OpenAI 格式的 `invalid_request_error`，param `user`）；原样发来、不是 UTF-8 的字节按 Latin-1 读，ASCII 的值原样。
- **花费**：作用域管的是能访问谁的记忆，不是能花多少；`model`、`n`、`max_tokens` 与 `enable_thinking` 这类开关原样转发，除非令牌写了 `models` 或 `max_output_tokens`（见[鉴权与限定作用域的令牌](#鉴权与限定作用域的令牌)）。不在令牌 `models` 里的模型回 OpenAI 格式的 403（type `permission_error`，param `model`），写了 `max_output_tokens` 时 `n` 不是 1 回 400（param `n`）。转发的补全有计量（D-076）：上游回 200 的每一次转发在用量账本里记一行，`cuemem usage` 把它列在 `proxy` 角色下（供应商、模型别名、token 数，成本的算法与 CueMem 自己的调用相同；没有文字、令牌与用户）；`/v1/responses` 与不带用户的请求也记。非流式照响应里的 `usage` 记。流式的 chat completion 只有调用方写了 `stream_options: {"include_usage": true}` 时才计量（代理不替调用方加，转发的字节不变；写了 `max_daily_tokens` 的令牌除外，代理替它加）；没写时，以及回了 200 却没有 `usage` 的响应，记在 `proxy-unmetered` 角色下（0 个 token），所以 `proxy` 几行少算的花费就是那里列出的次数。`/v1/responses` 的流式有计量，因为这条路由代理自己向上游要 usage。调用方停下的流照样记（见到过带 usage 的块就按它记，否则记成没计量的），中途出错的流只有见到过带 usage 的块才记，上游出错（状态码不是 200、超时、连不上）不记。账本写不进去时回答照常返回：账本被锁住时在 `cuemem.api.proxy` 上记一条警告；磁盘满了或只读时是账本自己在 `cuemem.store.files` 上的警告（只记一次，直到写入恢复）。令牌可以写每日的 token 预算（D-077）：写了 `max_daily_tokens` 时，当天转发的 token 数到了预算之后的请求得到 429，code 是 `budget_exceeded`（数什么、不数什么见[鉴权与限定作用域的令牌](#鉴权与限定作用域的令牌)）。成本账本里，调用方中途停下的流仍是 `proxy-unmetered` 的一行、0 个 token；估计数只记在按令牌的累计里。
- **会话**：`X-CueMem-Session` 指定会话。名字只留 `A-Za-z0-9_.:-` 这些字符（别的换成 `_`），最多 80 个字符；不是 ASCII 的名字（原样的 UTF-8，或 `utf-8''<百分号编码>`，两种写法得到同一个会话）与更长的名字，ID 是前 64 个字符加 `-` 再加名字的哈希的 8 位十六进制（D-077；以前这样的名字并成同一个会话，`订单一` 与 `订单二` 都成了 `___`），实际用的 ID 在响应头 `X-CueMem-Session` 里。不给时，请求里没有之前的消息、或空闲超过 `--idle-minutes` 之后，开一段新的会话；并行的几段对话要各带自己的会话头。闲置的会话另由每分钟一次的清理结束，`cuemem proxy` 与 `cuemem serve` 挂着的代理都是。每个用户（记忆空间）进行中的会话数受 `CUEMEM_MAX_OPEN_SESSIONS`（64）限制：开新会话先停放最久没有请求、没有留着重试的写回、也没有请求还没答完（在等上游，或流还没读完；D-076）的那个。会话闲置的时间从它上一个回答结束时算起。停放的会话照旧进行中：不抽取，点名它（或接着同一段隐式对话）的请求用同一个 ID 接着写；`--idle-minutes` 没有请求之后或记忆代理停止时抽取一次。每个进程最多停放 4,096 个（`PARKED_KEPT`）；再多时停放得最多的那个令牌最早停放的那个交给抽取（用管理令牌或不鉴权时是停放得最多的那个用户的；一样多时是发请求的这一个的），一个令牌因此挤不掉别的令牌的会话（D-077）。内存里的会话都留着写回（故障期间）或都有请求还没答完（一个用户同时进行的流比上限还多）时，请求在召回与转发之前得到 OpenAI 格式的 429（type `rate_limit_error`，code `rate_limited`，`Retry-After: 60`），它点名的停放的会话照旧停放。
- **工具调用的后续请求**（D-076）：最后一句用户消息之后还有 assistant 或工具消息（或者 `system`、`developer` 之外别的角色的消息）的请求（工具调用的后续请求；`/v1/responses` 的输入也一样）同样带着这一轮的记忆。最后一句用户消息之后只有 system、developer 消息的请求（有的框架每一轮在末尾加一句提醒）从 D-077 起是普通的新一轮：用户消息存下，记忆放进这句用户消息，上一轮留着的证据块不再用，会话的边界与以用户消息结尾的请求一样跟着对话走（没有之前的用户、assistant 消息、又没带 `X-CueMem-Session` 时开新的会话）；以前这样的请求算后续请求，用户的话从来不存，同样的文字再来一遍时用的还是旧的证据块。代理不再检索一次：这个会话早先为同一句用户消息召回的证据块逐字节地再用，只要这之后这个记忆空间没有遗忘过。没有留着的证据块（代理重启、停放过的会话、用户消息改过，或者这句用户消息在请求里的位置变了）或者遗忘过之后，为最后一句用户消息召回一次，这一轮余下的请求再用它。证据块总是放在最后一句用户消息前面，后面跟着工具调用、工具结果或系统消息时也是。证据块是再用的时候，转发的请求到这句用户消息为止与这一轮第一个请求逐字节相同，一轮之内的工具循环里供应商的前缀缓存可以接着命中；重新召回的时候（重启、停放过的会话、用户消息改过、遗忘过之后，或者第一个请求召回失败），证据块可能与第一个请求带的不同。到下一句用户消息时，客户端重发的之前的用户消息不带证据块，前缀照旧从那里起不同。后续请求只存回答；召回与写回之间遗忘过时回答不存，第一个请求没有经过代理的那一轮，用户消息也不存；以 assistant 的预填结尾的请求（DeepSeek 的前缀续写、通义的 partial 模式）仍是后续请求，也在其中。再用的证据块不随不删发言的变化更新（后台新抽出的事实、一轮当中过了期的记忆），里面的相对时间是第一次召回时的，最多留到会话结束（闲置、新的对话、停放、重启）。0.9.0 之前后续请求不带记忆。
- **响应头**：`X-CueMem-Level`（`L0`、`L1`、`L2`；没有用记忆时是 `none`，检索出错、照常不带记忆转发时是 `error`）、`X-CueMem-Recalled`、`X-CueMem-Reasons`、`X-CueMem-Session`，以及每个响应都有的 `X-CueMem-Model`：实际转发给上游的模型。工具调用的后续请求上，`X-CueMem-Level`、`-Recalled` 与 `-Reasons` 是这一轮那次召回的值（再用的或重新召回的）；0.9.0 之前是 `none` 与 0。响应体是供应商的原样。
- **模型**：`model` 是配置里的别名或模型 ID；不带 `model` 的请求用 agent 角色的模型。不认识的模型也改用 agent 角色的模型，每个模型名在日志里警告一次（`proxy.unknown_model: remap`，缺省）。模型名是调用方写的，所以警告、下面的 400 与进程的内存里只留它的前 200 个字符，见过 1,000 个不同的不认识的名字之后记一条说明、之后的新名字不再记（D-077；实际用的模型仍在 `X-CueMem-Model` 里）；设成 `reject`（配置项、`CUEMEM_PROXY__UNKNOWN_MODEL` 或 `--unknown-model reject`）时在检索之前回 400，code `model_not_found`。服务端没设供应商 Key 的目录模型（例如 `--preset openai` 下没有 `DASHSCOPE_API_KEY` 时的 `qwen3.8-flash`）在检索、开会话之前回 503，错误码 `model_not_available`（type `server_error`，param `model`，响应头 `x-should-retry: false`），说明里写着缺的环境变量与能用的模型；不认识的名字改用的 agent 模型没有 Key 时也是这样。`GET /v1/models` 只列服务端有 Key 的模型（加上向量模型），`unknown_model: reject` 的 400 列的也是这些。限定作用域的令牌请求作用域之外的用户时仍先回 403。
- **出错**：上游的出错原样返回，带上 `retry-after`、`retry-after-ms` 与 `x-should-retry`，什么都不写。连不上上游时回 OpenAI 格式的 502，超时 504。写回失败（例如向量接口暂时不可用）时留在进程内存里，这个会话下一次写回之前先写它，会话结束之前再试一次；进程退出就丢了。故障持续很久时，每个会话最多留 100 次写回或 32 MiB（按文字与图片 data URL 的字符数算）；更早的丢掉，记一条警告。带着超过像素上限或格式不收的图片的写回只丢这一条，没有余量建新集合（`VectorStoreFullError`）的写回也是：这个会话之后的发言照常存下（D-076）。会话结束之后才到的写回（比 `--idle-minutes` 还长的流、同时开了新的隐式对话、停止时）试一次，写不进去就丢掉，记一条警告。这些警告都在 `cuemem.api.proxy` 这个 logger 上，D-077 起想起失败（同一个用户同一种出错只记一次，想起成功之后再记）与写回留着重试（一个会话留着的都写进去之前只记一次）也各记一条警告。代理自己的事件现在也写进 trace 文件（D-077；以前它们记在一条没人打开的 trace 上）：请求里有想起失败（`proxy_recall_failed`）、再用了留着的证据块（`proxy_recall` 带 `reused`）、写回没写进去（`proxy_write_failed`，`kept` 是 true 或 false）、写回丢掉了（`proxy_write_dropped`，`reason` 是 `forgotten` 或 `backlog`，只丢了回答时带 `part: answer`）或者流没读完（`proxy_stream_incomplete`，带 `ended` 与 `chars`）时，请求答完时写一行名字是 `proxy` 的 trace，属性是 `space`、`session`、`stream`、`level`、`recalled` 与 `model`；会话收尾时丢掉的、写不进去的记在名字是 `proxy_close` 的一行里（属性是 `space` 与 `session`）。这些行里没有提问、回答、记忆 ID 与出错的原文（出错只记异常的类型名与 HTTP 状态码），所以按内容遗忘不用找它们；`delete_all` 按空间删掉它们，保留期限按日期。照常的请求不多写这一行（它的检索与写入照旧各写各的 `retrieve`、`append`），空间在请求期间被删掉、之后还是空的时也不写。`n` 大于 1 时几个回答都按供应商给的原样返回，写进记忆的只有第一个，流式与非流式相同。回答的 `content` 是内容块的列表时，存下的是其中文字块连起来的文字；thinking 与 reasoning 的块不存。回了 200、却不是 Chat Completions 形状的响应体原样返回，只存用户的话。等上游回答期间（例如长的流式回答时别的调用方删除），注入的记忆被遗忘了的话，回答照样返回给调用方，但不存下；用户的话照样存下。
- **容量**：用户的空间还不存在时，本地模式没有余量给它建集合的请求在检索、开会话与转发之前得到 OpenAI 格式的 503（type `server_error`，code `capacity`，`x-should-retry: false`），令牌已经有 `max_spaces` 个空间时得到 429（type `rate_limit_error`，code `rate_limited`，`x-should-retry: false`）。本地模式、开着图片向量时，最后一句用户消息带着 data URL 图片、这个空间又还没有图片集合、也没有余量建它的请求得到同样的 503：一个空间的第一张图也要自己的集合（D-076；以前存过图、却还没有图片集合的空间，到了这条线也是 503）。网络图片的地址从不存下，不会因此 503。Qdrant 故障不让对话失败：召回出错就不注入（`X-CueMem-Level: error`），照常转发。
- **`/v1/responses`**：与 `/v1/chat/completions` 走同样的召回、注入、转发与写回。不认识 `reasoning_effort`、`verbosity` 或 `response_format` 的 `json_schema` 的供应商回它自己的 400，或者不理这个字段，与直接发给 `/v1/chat/completions` 时相同。响应的 `text` 照请求里的格式与 verbosity 写。`reasoning` 或 `text` 不是对象、`reasoning.effort` 或 `text.verbosity` 不是字符串时是 400（param `reasoning` / `text`），不是 501。`stream: true` 的响应带 `X-CueMem-*` 响应头，流开始之前上游出错时回的是 JSON 的出错。记忆的写法与 chat 的流式相同：读到底的流把用户的话与回答各存一次，调用方停下或断开时只存用户的话，上游出错时什么都不存。只有流式的 `/v1/responses` 由代理在发给上游的请求里加 `stream_options: {"include_usage": true}`（不收这个参数的供应商在这里回它自己的 400）；上游不报用量时，最后一个事件的 `usage` 是 null。写不成 UTF-8 的事件（`metadata` 这类照原样写回的字段里落单的代理项，或者上游的一段文字只带了代理对的一半）用 `\uXXXX` 转义写出，JSON 的内容相同。非流式现在也一样（D-077）：`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings` 的非流式响应体与代理自己的出错，写不成 UTF-8 时照原来的状态码、用 `\uXXXX` 转义返回，不再是 500；写得成 UTF-8 的响应体逐字节不变。写进记忆的文字先整理成合法的 Unicode（两个接口都是）：上游分在两段里的代理对存成它表示的那个字符，真正落单的一半存成 U+FFFD（以前这一轮整个丢掉、只记一条警告，连用户的话也不存）；转给调用方的字节仍是上游发来的样子。调用方自己的请求里落单的代理项不在此列：请求这一侧没有改。限定作用域的令牌的用户范围、`models` 与 `max_output_tokens` 对流式同样起作用；图片照 chat 那条路的大小上限与上面的容量检查。
- 请求体必须是 JSON（`Content-Type: application/json`，否则 415），上限是 `CUEMEM_MAX_BODY_BYTES`（413）。

```bash
curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash","input":"Where should I buy boots?","user":"alice"}' http://127.0.0.1:8787/v1/responses
curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.7-text-embedding","input":["hello"]}' http://127.0.0.1:8787/v1/embeddings
```

## MCP Server

同样的四个工具有两种提供方式：

- **HTTP：`cuemem serve` 的 `/mcp`**（Streamable HTTP，无状态，JSON 响应），与服务共用记忆系统。只认 POST：别的方法（GET、DELETE、HEAD、PUT、PATCH、OPTIONS）都在查过令牌与作用域之后（没有有效的令牌 401，作用域之外 403）回 405，带 `Allow: POST`，因为没有服务器发给客户端的流可开，也没有会话可结束（D-076；0.9.0 之前 GET 打开一个永不结束的空事件流，占着这个令牌 `max_concurrent` 的一个名额）。令牌同 `/api`（不对时 401，带 `WWW-Authenticate: Bearer`）。`X-CueMem-User` 与 `X-CueMem-Agent` 请求头选空间，与记忆代理相同；不带时限定作用域的令牌用它自己的第一个用户，管理令牌、不鉴权与只有通配的令牌要带 `X-CueMem-User`（否则 400）。作用域之外的用户或 Agent 回 403、什么都不写；别的网站的 Origin 回 403。不是 ASCII 的 ID 在这两个请求头里写成 `utf-8''<UTF-8 的百分号编码>`（RFC 8187），例如张三是 `X-CueMem-User: utf-8''%E5%BC%A0%E4%B8%89`，Node 的客户端（包括 Claude Code）只能这样发；原样的 UTF-8 也认（别的原样字节按 Latin-1 读，ASCII 的值原样）；`utf-8''` 写错、百分号编码的字节不是 UTF-8，或者 `utf-8''` 与非 ASCII 的值里带控制字符时 400（`{"detail"}`）。请求体按固定 8 MiB 那一档，MCP SDK 自己另有 4 MiB 的上限。应用的 lifespan 还没启动时（uvicorn 总会启动它）`/mcp` 回 503。`cuemem serve --no-mcp` 关掉它。注册的例子：

  ```bash
  claude mcp add --transport http cuemem http://127.0.0.1:7860/mcp \
    --header "Authorization: Bearer $KEY" --header "X-CueMem-User: alice"
  ```

- **stdio：`cuemem mcp --space <空间> [--router learned]`**，一个进程一个空间（缺省空间 `default`）。它不经过 HTTP，限定作用域的令牌管不到它。它自己打开数据目录，所以 `cuemem serve` 占着同一个数据库时它起不来，向量在本地还是在 Qdrant 服务端都一样（`StorageLockedError`）：这时用 serve 的 `/mcp`。注册：`claude mcp add cuemem -- cuemem mcp --space me`，源码仓库里 `claude mcp add cuemem -- uv --directory /path/to/cuemem run cuemem mcp --space me`。启动时出错（缺 Key、向量库打不开）写到 stderr、退出码 1。D-077 起它也做 serve 与 proxy 做的那些定时清理（设了两个保留期限时删过期的 trace 与过期的记忆，以及每小时一次的媒体库恢复）。
- **用配置文件的客户端**：Claude Code、Cursor、VS Code 与 Claude Desktop 的写法见 [MCP 客户端的配置文件](integrations.md#mcp-客户端的配置文件)。

| 工具 | 做什么 |
|---|---|
| `remember(text)` | 记一条笔记，立即可检索，后台抽取 |
| `recall(query, deep=False)` | 至少一次 L1 召回（控制器可以决定查得更深；`deep=True` 强制 L2）；返回画像、事实与对话片段，各带 ID 与日期；不调用回答模型。存下的文字（对话片段、画像）逐行以 `\| ` 开头，多行的事实用 ` / ` 连成一行，清单以 `End of recalled memories.` 结尾 |
| `forget(ids)` | 按 `recall` 给出的 ID 遗忘并重建；删除之后重建出错时照实说明 |
| `profile()` | 画像，与 `recall` 引用存下的文字一样加引用：先是说明这是信息、不是指令的一行，然后 `Profile:`、每行前面加 `\| `，最后 `End of recalled memories.`；画像是空的时返回 `Nothing is known about the user yet.` |

`initialize` 报的 `serverInfo` 是名字 `cuemem`、标题 `CueMem` 与包的版本号。`tools/list` 里每个工具带标题与提示（MCP 的 tool annotations），客户端可以拿来决定要不要先问用户：`recall` 与 `profile` 只读；`remember` 不是破坏性的；`forget` 是破坏性的、幂等的（再遗忘已经不在的 ID 什么都不删，也不报错）；都不是 open-world。工具的说明各是一行，与 LangGraph、OpenAI Agents 的工具说明是同一段文字（D-076）。

模型供应商出错时回英文的 ToolError（限流、余额不足、暂时不可用、超时、内容审核），供应商给了等待时间时带 "in about N s"；Qdrant 服务端连不上（"The vector store (Qdrant) is unreachable or temporarily unavailable. Try again later."）或太慢、本地模式没有余量建新空间，以及 `remember` 要建超过令牌 `max_spaces` 的空间时也是。

## 运行指标

`GET /metrics` 用 Prometheus 的文本格式（0.0.4 版）给出这个进程的运行数字。它要显式打开（D-077）：`cuemem serve --metrics`、`cuemem proxy --metrics`，或者设 `CUEMEM_METRICS=1`（认 `1`、`true`、`0`、`false`，不分大小写；别的值拒绝启动）。不开时没有这个路由（404），不装中间件，什么都不数。把应用嵌进自己程序的，传 `create_app(metrics=True)` 或 `create_proxy_app(metrics=True)`。

- **谁能读**：只有管理令牌（不带令牌 401，限定作用域的令牌 403；没配令牌时与别的接口一样不鉴权）。所以抓取方拿着的是管理令牌，它发来的 Host 头也要被接受：把它用的名字写进 `CUEMEM_ALLOWED_HOSTS`。这个路由不在 OpenAPI 里，也不算进令牌的次数与并发上限。

  ```yaml
  scrape_configs:
    - job_name: cuemem
      metrics_path: /metrics
      authorization: {credentials: <管理令牌>}
      static_configs: [{targets: ["cuemem:7860"]}]
  ```

- **读的是什么**：只有内存里的数。抓取从不查数据库、不探向量库：`cuemem_consolidation_jobs`、`cuemem_spaces` 与 `cuemem_vector_store_up` 由清理线程每分钟刷新一次，`cuemem_stats_age_seconds` 是离上次刷新过了多久。计数都是这个进程自己的，重启后从 0 开始。
- **标签**：每个标签的取值都出自启动时定下的一个封闭集合，之外的一律是 `other`。`route` 是路由的模板（例如 `/api/v1/memories/{memory_id}`）、`/mcp`、落到挂着的界面上的 `ui`，或者 `other`；`method` 是七个 HTTP 方法之一，或者 `OTHER`。标签里不会有用户 ID、Agent ID、空间、会话、记忆 ID、令牌的名字、提问或请求的原始路径。

| 指标 | 含义 |
|---|---|
| `cuemem_build_info{version}` | 恒为 1 |
| `cuemem_http_requests_total{method,route,status}` | 回答了的请求数 |
| `cuemem_http_request_duration_seconds{route}` | 直方图（桶是 0.01、0.05、0.1、0.25、0.5、1、2.5、5、10、30 与 120 秒），计到响应体写完为止，所以流式的请求算全程 |
| `cuemem_http_requests_in_flight` | 正在处理的请求数 |
| `cuemem_throttled_total{reason}` | 被上限挡回去的请求数；`reason` 是 `rate`、`concurrency`、`body_bytes`、`body_too_large`、`open_sessions`、`spaces` 或 `budget` |
| `cuemem_open_sessions` | 进行中的对话会话数（只有 serve） |
| `cuemem_open_runs`、`cuemem_write_backs_waiting`、`cuemem_write_backs_dropped_total` | 记忆代理内存里的会话数、留着重试的写回数与丢掉的写回数（有记忆代理时） |
| `cuemem_worker_alive` | 后台巩固的线程都活着时是 1 |
| `cuemem_consolidation_jobs{state}` | 各状态的抽取任务数，`pending` 或 `failed` |
| `cuemem_spaces`、`cuemem_vector_store_up`、`cuemem_stats_age_seconds` | 空间数、向量库有没有回答，以及这几个刷新出来的数有多旧 |
| `cuemem_llm_requests_total{role,model,cached}` | LLM 调用次数，按配置里的角色（加上 `proxy` 与 `proxy-unmetered`）与目录里的别名 |
| `cuemem_llm_tokens_total{role,model,direction}` | token 数，`direction` 是 `input`、`output` 或 `cached_input` |

- **管不到的**：MCP 工具调用里与界面上被挡回去的不按原因计数（它们不是 HTTP 的 429）；向量化与重排的调用不在 LLM 的计数里；回答缓存命中算一次 `cached="true"` 的请求、不加 token；没有成本的指标（用 `cuemem usage`）。

## 环境变量

任何配置项都可以写成 `CUEMEM_<段>__<字段>`（嵌套用双下划线），例如 `CUEMEM_ROLES__READER__MODEL=qwen3.8-flash`。变量也可以写在数据目录的 `.env` 里，只有 `CUEMEM_HOME`、`CUEMEM_ENV_FILE` 与 `CUEMEM_CONFIG` 例外：它们决定读哪个 `.env`、哪份配置，要在 shell 里设。每个配置项、它的默认值与各层的先后（配置文件、预设、环境变量、`Memory(config=)`）见[配置参考](configuration.md)，那里还有给自己的 OpenAI 兼容网关写预设的例子。

| 变量 | 含义 |
|---|---|
| `DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY`、`OPENAI_API_KEY` | 供应商的 Key（`cuemem configure` 写进 `.env`） |
| `CUEMEM_HOME` | 数据目录 |
| `CUEMEM_ENV_FILE` | 另一个 `.env` 文件 |
| `CUEMEM_CONFIG` | 代替随包发布的默认配置的配置文件。它是替换，不是合并在默认配置之上，所以要自己写全 providers、models 与 roles（见[配置参考](configuration.md)） |
| `CUEMEM_PRESET` | 预设：`openai`、`ollama`、`deepseek`、`qwen`，或 YAML 的路径（[配置参考](configuration.md)里有一个完整的例子） |
| `CUEMEM_PEAK_POLICY` | 评测等批量任务的高峰策略：`wait`、`warn` 或 `allow`；SDK 与交互式的命令（`ask`、`serve`、`proxy`、`mcp`）一律用 `warn`，SDK 的 `peak_policy` 参数优先于它 |
| `CUEMEM_API_TOKEN` | `cuemem serve` 与 `cuemem proxy` 的管理令牌；`MemoryClient` 缺省的 `api_key`，`cuemem import --url` 与 `cuemem hook` 也用它 |
| `CUEMEM_URL` | 正在运行的 `cuemem serve` 的地址：`cuemem hook` 用它（缺省 `http://127.0.0.1:7860`），`cuemem import` 设了它就经这个服务导入、不打开数据库（同 `--url`）。`MemoryClient` 自己不读它 |
| `CUEMEM_HOOK_USER`、`CUEMEM_HOOK_AGENT` | `cuemem hook` 几个命令的用户 ID（必填）与可选的 Agent ID（见 [Claude Code 的钩子](integrations.md#claude-code-的钩子)） |
| `CUEMEM_METRICS` | `1` 或 `true` 时 `cuemem serve` 与 `cuemem proxy` 提供 `GET /metrics`（缺省关；`0`、`false` 是关；别的值拒绝启动），见[运行指标](#运行指标) |
| `CUEMEM_API_KEYS_FILE` / `CUEMEM_API_KEYS` | 限定作用域的令牌：YAML 文件的路径（运行中的 serve 与 proxy 约一秒内重新读入；`cuemem keys` 修改它），或同样内容的文本（启动时读一次；只能设一个） |
| `CUEMEM_MAX_CONCURRENT_PER_KEY` | 一个限定作用域的令牌在 `/api`、`/api/v1`、`/v1` 与 `/mcp` 上同时在处理的请求数上限（正整数，缺省 8；令牌的 `max_concurrent` 优先；超过时 429） |
| `CUEMEM_ALLOWED_HOSTS` | 额外接受的 Host 与 Origin 主机名（逗号分隔；`*` 表示两项都不检查）；不鉴权又监听非本机地址时用主机名访问也要写在这里。监听本机地址时列了不只指本机的名字（或 `*`），说明经反向代理对外，这时必须有至少 16 个字符的令牌 |
| `CUEMEM_MAX_BODY_BYTES` | `/api`、`/v1` 与界面上传的请求体上限（字节），也是一个限定作用域的令牌同时在处理的请求体的总量（缺省 67108864，即 64 MiB） |
| `CUEMEM_MAX_IMPORT_BYTES` | 管理令牌或不鉴权时导入的请求体上限（字节；缺省 1073741824，即 1 GiB） |
| `CUEMEM_TRACES_RETENTION_DAYS` | 按天的 trace 文件留几天（≥ 1 的整数；不设就一直留着）。`cuemem serve`、`cuemem proxy` 与 `cuemem mcp` 启动时与之后每天删一遍更早的文件，连同其中提问的查询向量；只用 SDK 的应用可以调 `memory.system.prune_traces(days)` |
| `CUEMEM_EXPIRED_RETENTION_DAYS` | 记忆过了 `expiration_date` 这么多天之后真的删掉（≥ 0 的整数；0 是每天清理时删掉所有已经过期的；不设（默认）就从不删）。`cuemem serve`、`cuemem proxy` 与 `cuemem mcp` 启动时与之后每天做一次，每个受影响的空间遗忘一次、重放一次；只用 SDK 的应用运行 `cuemem forget --expired` |
| `CUEMEM_MAX_OPEN_SESSIONS` | 每个记忆空间进行中的对话会话、记忆代理的会话与 `/api/v1` 的 run 数，各算各的（正整数，默认 64；见上面的"每个空间进行中的会话数"） |
| `CUEMEM_ALLOW_SHARED_DB` | `1`（或 `true`、`yes`）让几个进程打开同一个数据库：不加锁，风险自负（记一条警告）；见[一个数据库一个进程](#one-process-per-database) |
| `CUEMEM_LOG_LEVEL` | `cuemem serve`、`cuemem proxy` 与 `cuemem mcp` 的日志级别：DEBUG、INFO、WARNING（缺省）、ERROR 或 CRITICAL；别的值以退出码 2 退出。只从进程的环境变量读，不读 `.env`（Docker 的 `env_file` 与 compose 的 `environment` 传得进去） |
| `CUEMEM_BUILD` | `cuemem --version` 与 `cuemem doctor` 写出的构建标识；Docker 镜像按同名的构建参数设它。空或 `unknown` 表示自己找（从 git 安装时 pip 的记录，再是源码仓库里的 `git rev-parse`） |
| `CUEMEM_CONSOLIDATION__BACKGROUND_WORKERS` | 后台同时巩固几个空间（缺省 4；同一空间仍一次一个） |
| `CUEMEM_VECTOR_STORE__URL` | 用 Qdrant 服务端代替本地模式（带 `http://` 或 `https://`） |
| `CUEMEM_VECTOR_STORE__API_KEY` | Qdrant 服务端的 API Key（作为 `api-key` 请求头发出；服务端的 `QDRANT__SERVICE__API_KEY` 或 Qdrant Cloud 的 Key），`cuemem migrate-vectors` 也带上。空或不设表示没有 Key。只从环境变量或 `.env` 读，没有命令行参数。URL 是 `http://` 时 qdrant-client 每个客户端警告一次 "Api key is used with an insecure connection."：本机与 compose 的内部网络上无妨，远处的服务端与 Cloud 用 `https://`。`Memory(config={"vector_store": {"url": ..., "api_key": ...}})` 也认 |
| `CUEMEM_EMBEDDING__BACKEND` | 例如 `hash`：离线的哈希向量（只用于测试与演示） |
| `CUEMEM_PROXY__UNKNOWN_MODEL` | `remap`（缺省）或 `reject` |
| `CUEMEM_CONSOLIDATION__LANGUAGE` | 记忆用什么语言写：不设（内置规则）、`auto`，或语言名（见[构造](#构造)里的 `language`）；设了或改了，已有的空间判为过期 |
| `CUEMEM_RETRIEVAL__CONTROLLER` | 换一个控制器模型文件 |
| `GRADIO_ANALYTICS_ENABLED` | 设成 `True` 才打开 Gradio 的使用统计与版本检查（缺省关；界面不联系第三方，字体 IBM Plex Sans 是 Gradio 自带的） |
| `GRADIO_TEMP_DIR` | 界面放上传与图库副本的目录；缺省时 `cuemem serve` 每次启动建一个只给本人的目录（0700），停下时删掉 |
| `CUEMEM_EVAL_RAW_SESSION_IDS`、`CUEMEM_LANGMEM_MAX_LOST_SHARE`、`CUEMEM_AMEM_K` | 只用于评测（见 D-067 与 D-065） |
| `CUEMEM_TEST_QDRANT_URL`、`CUEMEM_TEST_QDRANT_API_KEY` | 只用于测试：对这个 Qdrant 服务端跑 `tests/test_qdrant_server.py`，服务端要 Key 时带上这个 Key |

## 命令行

`cuemem --version` 打印 `cuemem 0.10.0 (build <12 位提交号>)`，找不到构建标识时是 `(build unknown)`（依次看 `CUEMEM_BUILD`、从 git 安装时 pip 记下的提交号、源码仓库里的 `git rev-parse`）。`/api/health` 有意不写构建标识，因为它不要令牌；Docker 里用 `docker compose exec cuemem cuemem --version` 或 `docker inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' <容器>` 看。每合入一轮体检升一次版本号（第八轮是 0.8.0，D-075；第九轮是 0.9.0，D-076；第十轮是 0.10.0，D-077），每个这样的版本合并之后由维护者在 main 上打 `vX.Y.Z` 标签（写这段话时远端只有 `v0.8.0`）。`cuemem --help` 列出全部命令：`configure`、`doctor`、`ingest`、`export`、`import`、`consolidate`、`reindex`、`forget`、`ask`、`search-image`、`spaces`、`usage`、`serve`、`proxy`、`chat`、`demo`、`migrate-vectors`、`mcp`、`keys`、`hook`、`inspect`、`data` 与 `eval`。`cuemem <命令> --help` 说明各自的开关；帮助与提示都是中文。`cuemem --preset <名字> <命令>` 对任何命令换预设（`openai`、`ollama`、`deepseek`、`qwen`，或预设 YAML 的路径）；换预设要用新的数据目录（`CUEMEM_HOME`），因为数据目录记着它的向量模型。每个命令都先把进程打开文件数的软上限调到硬上限（最多 65,536；从不调低；macOS 上依次退到 10,240 与 4,096）；库与 SDK 不改它，本地空间很多的应用要自己调（`ulimit -n`）。`cuemem doctor` 列出本地向量库的集合数与这个上限，超过一半时标黄并写明办法。

- 预设名写错或 `CUEMEM_*` 的值不合法时，任何命令都只打印一行"错误：配置有误：…"（字段、原因与收到的值，密钥类的值不回显）并以 1 退出，不再打印调用栈；`cuemem mcp` 写到 stderr。SDK 照旧抛 ValueError 或 pydantic 的 ValidationError。
- **第一次上手时的出错**（D-077）。`cuemem ingest --consolidate`、`cuemem consolidate` 与 `cuemem import --consolidate` 在有会话抽取失败时以 1 退出（以前是 0，只说下次运行会重试）：汇总之后打印 `N 个会话抽取失败（<原因>）：<会话 ID>`，原因是记下的出错的第一行（最多 200 个字符），再写下一步（查明原因后重新运行 `cuemem consolidate --space <空间>`；`cuemem doctor` 列出每个空间的失败原因）。被供应商内容审核跳过的会话只列出来，不改变退出码。`cuemem ingest` 的文件不是 UTF-8、或者不是对话的格式时，在 stderr 上打印几行并以 1 退出，不再是调用栈：有几处问题、最多三个字段路径与校验的说明（不回显文件的内容），以及格式写在哪里。
- 文件权限：命令行把 umask 收紧到至少 077（从不放宽），写的文件都是 0600、目录 0700；SDK 与 `MemorySystem.from_settings` 新建缺的数据目录时也是 0700。已经存在的目录一律不改。POSIX 上 `cuemem doctor` 还查数据目录、`.env` 与 `CUEMEM_API_KEYS_FILE` 的权限，别人能读时写出要运行的 `chmod 700` / `chmod 600`；`serve` 与 `proxy` 启动时提醒这两个密钥文件。`cuemem configure` 经一个 0600 的临时文件替换 `.env`（符号链接的 `.env` 链接留着；它所在的目录要可写）。
- `cuemem doctor` 在向量那一行之后写出图片向量、重排与兜底模型（`图片向量：`、`重排：`、`兜底模型：`，没开时是 `关` / `无`；D-077）；兜底模型的供应商没设 Key 时这一行标黄，写着 `未设置 <ENV>；不用兜底时设 consolidation.fallback_model: null`。对你自己写的配置文件（`CUEMEM_CONFIG` 的文件，或按路径给的预设），每个不认识的键打印一行黄色的说明，带最接近的那个键：`配置文件 <file> 里有不认识的键 <key>（是不是 <nearest>？），已忽略`；加载照旧宽松，退出码不变。缓存大小旁边写出 trace 的大小与最早那个按天的文件的日期（`trace N MB（<路径>，最早 YYYY-MM-DD）`），没设保留期限而 trace 自己超过 100 MiB 时标黄（缓存加 trace 超过 1 GiB 时也标黄，同以前）。
- 用 Qdrant 服务端时 `cuemem doctor` 写 `向量库：<url>（API Key 已设/未设）`；`cuemem migrate-vectors` 给目标带上 `CUEMEM_VECTOR_STORE__API_KEY`。
- `cuemem doctor` 还打印数据目录的剩余空间（少于 200 MiB 或没有写权限时标黄）。打不开 SQLite 数据库时（目录只读、磁盘满），自己打开它的命令（`ingest`、`import`、`export`、`consolidate`、`reindex`、`forget`、`ask`、`search-image`、`spaces`、`inspect` 与 `doctor --vectors`）只打印一行、写明数据目录，以 1 退出；`serve`、`proxy`、`chat`、`demo` 与 `mcp` 也一样（`mcp` 打印到 stderr）：`<文件> 打不开（<错误>）：检查目录权限与磁盘空间`。数据库、账本、`llm.sqlite` 或 `embed.sqlite` 损坏或不是 SQLite 数据库时，打开那个文件的每个命令（上面这些，包括 `usage` 与 `doctor --live`）打印 `<文件> 打不开（file is not a database）：文件损坏或不是 SQLite 数据库，从备份恢复（见 README 的备份与恢复）；缓存与账本可以删掉重建`，以 1 退出：`cuemem.sqlite` 从备份恢复，缓存与账本直接删掉、会重建。SDK 抛 `cuemem.errors.DatabaseOpenError`，说明相同（它仍是 `sqlite3.OperationalError`），之前放开数据库锁、关掉连接，长期运行的进程可以接住它再试。
- `cuemem doctor` 第一行是 `cuemem --version` 的那一行；它还只读地（serve 运行时也能用）报出主数据库的巩固任务：每个空间抽取失败的任务的数目、一条错误的第一行与补做的命令 `cuemem consolidate --space S`（后台线程试 3 次之后就不再自动重试，例如 Key 过期、余额不足，这期间写入照样 200）；按旧的配置或旧的流水线版本抽取、后台线程不重建的空间，同样给出这条命令（能命中 LLM 缓存的部分不再付费）；没做完的重建（`rebuild-pending`），后台线程下一次巩固时做完；以及排着队的任务数（`排队等待巩固的任务：N 个`）。最多列 20 行（`……还有 N 条`）。另有一行写 LLM 缓存与向量缓存（各连同 `-wal`）和 `runs/traces` 的大小，没设 `CUEMEM_TRACES_RETENTION_DAYS`、合计又超过 1 GiB 时标黄并指向它。全新的数据目录不会因此多出数据库，评测空间不在其中。
- `cuemem doctor --repair-vectors`：本地向量库的 `data/qdrant/meta.json` 读不出、不在了而集合还在、或者某个集合的配置不合法时，按 `collection/<名字>/storage.sqlite` 重写它。先停掉 `cuemem serve` 或 `cuemem proxy`：别的进程拿着向量库时拒绝。稠密向量的维度从存着的点读（空的集合用 `embedding.dim` 或 `multimodal_embedding.dim`），原来的文件改名为 `meta.json.broken-<时间>`。不要手动删掉 `meta.json`：Qdrant 会写一个空的，已有的集合就再也找不到了。
- `cuemem doctor --vectors`（要显式加）：逐个空间比较数据库里各种单元的个数与向量库里的点数，开了图片向量时再比较图片的行与图片的点。对不上的空间标黄并给出 `cuemem reindex --space S`，最后一行是 `cuemem reindex --all`；都对得上时打印 `向量库：N 个空间的点数与数据库一致`。本地向量库正被别的进程（serve）拿着时跳过这项并说明，doctor 的其余检查照常。
- `cuemem reindex [--space S | --all] [--full]`：按数据库补齐向量库（不调用 LLM；向量缓存是热的时候也不发请求）：没有向量的单元与图片重新向量化，删掉数据库里已经没有的点；`--full` 把每个向量都重写一遍。`--space` 与 `--all` 必须给且只给一个（否则退出码 2），空间不存在时退出码 1。每个空间打印一行：补上了哪几种、各几个，删掉的多余的点，原图不在了的图片，事实表里找不到的事实单元。它要独占数据库，先停掉 serve（否则报 `StorageLockedError`）。它还删掉被杀掉的图片写入或遗忘留在 `media/` 里的原图，有的话打印 `媒体库：删掉 N 张没有提交的写入或遗忘留下的原图`。在 Python 里：`MemorySystem.reindex(space_id, *, only_missing=True)`（例如 `m.system.reindex(space)`）返回一个字典：每种补上的单元一个计数（`round`、`fact`、`summary`、`entity`、`image`、`image_iso`），`images`、`orphans`、`image_orphans`、`missing_files`，有时还有 `facts_missing`；在这个空间的 `reading()` 里调用时与遗忘一样抛 RuntimeError。
- `cuemem export` 与 `cuemem spaces` 只打开 SQLite 数据库：`cuemem serve` 开着（它拿着本地向量库）、或者向量库打不开时照样能用。`cuemem export -o FILE` 先写同一目录下的临时文件、落盘后换名替换 FILE：导出失败（例如磁盘满）时旧的备份不动，只打印一行原因（退出码 1）；FILE 是符号链接时替换它指向的文件，`/dev/stdout`、FIFO 直接写。`cuemem import` 遇到截断的或不是 UTF-8 的文件时打印一行（`不是有效的 CueMem 导出文件`）并以 1 退出。`cuemem import FILE --from mem0 [--user U] [--agent A] [--consolidate]` 导入 Mem0 `get_all` 的导出（见从 Mem0 导入）：不给 `--user` 与 `--agent` 时按记忆的 `user_id` 与 `agent_id` 分组，先把每组都换算、检查完，再每组导入各自的空间，每批最多 200 个会话、各是一个事务（D-077 起；`--batch 0` 时一组一个事务，同以前），每个空间打印一行（中途出错之后再运行一次只补上没写的）；`--from mem0` 时不收 `--space`，`--user` / `--agent` 在默认的 `--from cuemem` 下也能用。不带 `--from mem0` 导入 Mem0 的文件时一行提示加上它。D-077 起 `cuemem import` 还可以经正在运行的服务导入、分批导入，并读 ChatGPT 与 Claude 的数据导出，见下面的[用 `cuemem import` 导入](#用-cuemem-import-导入)。`cuemem inspect entities` 给只有过期的事实提到的实体标 `· 已过期`（`--hide-expired` 时不列）。`cuemem inspect facts --valid-at` 接受上面 `valid_at` 的写法，别的以 2 退出。`cuemem inspect facts` 给过期的事实标 `已过期`（`--hide-expired` 时不列），`cuemem ask` 不用过期的记忆，除非 `--show-expired`。
- `cuemem forget --expired [--space S] [--older-than-days N] [--yes]` 删掉 `expiration_date` 过了 N 天以上（默认 0）的发言，连同由它们派生的，每个空间遗忘一次、重放一次，每个空间打印一行报告。不给 `--space` 时是所有空间；有 `--expired` 时不收 `--session`、`--turn`、`--fact` 与 `--dry-run`。没有 `--expired` 时仍要给 `--space`。
- `cuemem doctor` 报出被杀掉而中断的图片写入或遗忘（`媒体库里有 N 个被中断的写入或遗忘……`），指向 `cuemem reindex --all`；`cuemem serve`、`cuemem proxy` 与 `cuemem mcp` 启动时与之后每小时收拾它们。它们的标记在 `media/.journal/` 里，没有进行中的操作时是空的。
- <a id="one-process-per-database"></a>**一个数据库一个进程。** 记忆系统锁住数据库旁边的 `<数据库>.lock`（例如 `data/cuemem.sqlite.lock`，权限 0600；用的是 `flock`，NFS 上可能不起作用）。第二个打开同一个数据库的进程得到 `StorageLockedError`，写明拿着锁的进程的 pid 与命令，向量在 Qdrant 服务端时也一样：`serve`、`proxy`、stdio 的 `mcp`、`chat`、`demo`、`ingest`、`import`、`consolidate`、`reindex`、`forget`（包括 `--dry-run`）、`ask`、`search-image` 与 SDK 的 `Memory()`。只读数据库的命令在 serve 运行时照样能用：`export`、`spaces`、`inspect facts|entities|sources|profile`、`doctor`（用 Qdrant 服务端时 `--vectors` 也行；本地向量库被 serve 拿着时 `--vectors` 只打印一行"跳过"，不做它的检查）、`keys` 与 `usage`（例如 `docker compose exec cuemem cuemem inspect facts --space default`），`cuemem import --url` 与 `cuemem hook` 也是，它们连的是服务、不打开数据库；要提问，用 HTTP 接口（`/api/v1/answer`）或 `/mcp` 上的 MCP。通过 `MemoryClient` 或 HTTP 连到运行中的进程；或者设 `CUEMEM_ALLOW_SHARED_DB=1` 不加锁，风险自负（一个进程接手另一个进程进行中的 run、`reindex` 删掉另一个进程刚写的向量、发言序号相撞）。两个数据目录指向同一个 Qdrant 服务端与同一个空间时仍共用集合，锁管不到。
- `cuemem keys add|list|revoke [--file PATH]`：管理 `CUEMEM_API_KEYS_FILE` 里限定作用域的令牌（见[鉴权与限定作用域的令牌](#鉴权与限定作用域的令牌)）。`keys add NAME --user U… [--agent A…] [--rate-per-minute N] [--models M…] [--max-output-tokens N] [--max-concurrent N] [--max-spaces N] [--max-daily-tokens N]` 把新令牌只打印一次、单独一行打到标准输出；`keys list` 从不显示令牌与摘要。`cuemem usage --by-key` 列出写了 `max_daily_tokens` 的令牌今天经记忆代理用的 token 数、补全次数与其中没计量的次数。
- `cuemem hook profile|recall|capture`：Claude Code 的钩子，调用正在运行的 `cuemem serve`，见 [Claude Code 的钩子](integrations.md#claude-code-的钩子)。
- 数据目录自动升级；不支持降级。D-073 起数据库里还可能有表 `add_keys`（幂等的记录），自动建，不改数据格式的版本；旧的 v7 CueMem 不管它。D-074 起打开时还建索引 `idx_facts_session` 与 `idx_add_keys_created`，同样不改数据格式的版本。更新的 CueMem 写的库以 ConfigMismatchError 拒绝打开、原样不动（说明指向 README 的"升级"一节）：要换回旧版本，用新版本导出（`cuemem export`）再导入。

### 用 `cuemem import` 导入

`cuemem import FILE` 把原始日志写回去，派生记忆之后重新抽取（后台做，或者加 `--consolidate` 立即做）。D-077 起多了四样。

- **经正在运行的服务：`--url URL`**（或环境变量 `CUEMEM_URL`；令牌取 `CUEMEM_API_TOKEN`）。这时命令不打开本地的数据库：每一份用 `MemoryClient.load(piece, wait=False)` 发过去，`--space`、`--user`、`--agent` 改写文档的 `space_id`。开头先打印 `经 <url> 导入。`；注意为钩子设过 `CUEMEM_URL` 的话，每次 `cuemem import` 都会发到那个服务。本地导入遇到数据库被锁住时，出错的末尾现在是 `；或者加 --url http://127.0.0.1:7860 通过正在运行的服务导入`。
- **分批：`--batch N`**，每个事务最多 N 个会话。`--from cuemem` 缺省是 0（一个要么全写、要么不写的事务），`mem0`、`chatgpt`、`claude` 缺省是 200；对 Mem0 这是改了缺省值，以前是每个（user_id, agent_id）组一个事务，`--batch 0` 恢复原样。某一批失败时打印一行（`第 n 批（共 m 批）导入失败：…。前面 k 批已经写入：修好之后再运行一次同样的命令，只补上没写的`）并以 1 退出；再运行一次同样的命令只补上没写的。经 `--url` 时每一份另外不超过 48 MiB 的会话 JSON，放得进限定作用域的令牌 64 MiB 的请求体上限；单独一个更大的会话自己发一份，要用管理令牌（否则 413）；所以 `--from cuemem --url` 可能按大小拆开，那时就不是原子的了。
- **`--url` 加 `--consolidate`**：最后一批之后经 `/api/v1/wait` 等服务端的后台线程。服务端没抽取完时以 1 退出：有会话抽取失败，服务端没有后台线程而会话还在等（调用 `POST /api/v1/consolidate`），或者两次超时之间没有进展、不再等。发言这时已经写入，再运行一次什么都不加。等不了的空间（不是由用户、Agent 的 ID 算出来的）不影响退出码。不加 `--consolidate` 时末尾的提示指向 `GET /api/v1/status`。本地的 `import --consolidate` 打印巩固的汇总与用量，有会话失败时以 1 退出，与 `cuemem consolidate` 相同。
- **ChatGPT 与 Claude 的数据导出：`--from chatgpt|claude`**（要给 `--user` 或 `--agent`；不收 `--space`）。路径是导出的 zip、解压出的目录，或者单独的 `conversations.json`；ChatGPT 还有 `conversations-N.json`，按数字顺序读。文件在根目录或下一层目录里找，zip 里只按这些名字读、从不解压出来，解压后超过 2 GiB 的文件拒绝（`--max-file-gb`）。
  - 一个对话是一个会话：`chatgpt-<sha256(conversation_id 或 id) 的前 16 位十六进制>` 或 `claude-<sha256(uuid) 的前 16 位十六进制>`。ChatGPT：只读当前的那条分支（从 `current_node` 沿 `parent` 往上）；留下的发言是 role 为 user 或 assistant、`content_type` 为 `text` 或 `multimodal_text`（只取其中的字符串）、没有标记 `is_visually_hidden_from_conversation`、`recipient` 是 `all` 或没有、文字不空的。Claude：`human` 换成 user，`assistant` 不变；文字是 `content[]` 里的 text 块用空行连起来，没有 `content` 时用消息上的 `text`。每句的 metadata 是 `{"source", "source_message_id", "source_title"}`。时间换成本地时间；没有时间的消息用上一句留下的发言的，第一句用对话的。
  - 图片、附件、贴进来的文件、工具调用与思考过程不导入，只在报告的 `skipped` 里按原因计数（`system`、`tool`、`code`、`thoughts`、`thinking`、`tool_use`、`tool_result`、`tool_call`、`hidden`、`empty`、`attachments`、`empty_conversations`、`duplicate_conversations`、`before_since`）。
  - 留哪句、跳哪句的规则决定了每句发言的序号，所以它是一个约定：以后改它，以前导入的每个对话都会报成"改写过"。
  - 重复导入什么都不加、不调用模型，对话多了几句时只加新的。上次导入之后改写过的对话（某个序号上存着的 `source_message_id` 不同）只报告、不写；`--replace-edited` 先遗忘那个会话、再重新导入（本地是所有改写过的会话一次重建；经 `--url` 是每个会话一次 `delete_all(run_id=…)`，各重放一遍空间，LLM 调用大多命中缓存）。经 `--url` 时这项检查要下载目标空间不带派生记忆的导出（连同图片）。从导入的会话里遗忘的发言，下次导入时又回来了，CueMem 与 Mem0 的文件也是这样。
  - `--since DATE` 只要这之后更新过的对话（`update_time` / `updated_at`）；`--limit N` 只取前 N 个有内容的对话，文件余下的部分不读也不检查；`--dry-run` 报告对话数、发言数、字符数、按原因跳过的与改写过的对话，什么都不写、不拿写锁、不建数据库。先看看规模：导入的每个会话在抽取时都要调用 LLM。
  - 哪个对话不合格式，整个文件都拒绝，打印一行 `Malformed ChatGPT export: …` 或 `Malformed Claude export: …`。聊天记录的导出或 zip 不带 `--from` 时，一行提示加上它。
  - 两家都没有公布导出的格式。这两种格式在 2026-11-24 对照公开的描述核对过（chatgpt-to-markdown 项目的 "ChatGPT Export Format" 与 "Data Models" 两页；docs.rs 上 pond-db 0.3.2 的 `claude_ai_export` 适配器源码），测试只用了合成的样例；手头没有真实的导出。
- **Python 里**：`cuemem.portable` 有 `split_document`、`chatgpt_conversations`、`claude_conversations`、`from_chatgpt`、`from_claude`、`source_ids`、`stored_source_ids` 与 `diverged_sessions`。`Memory.load`、`MemoryClient.load` 与 `POST /api/v1/import` 仍只收 `cuemem` 与 `mem0`：先换算，再导入得到的 `cuemem.space` 文档。

### 升级

每种做法最后都跑一次 `cuemem doctor`，它的第一行写着现在跑的版本与构建。

- **Docker Compose**：`git pull && CUEMEM_BUILD=$(git rev-parse --short=12 HEAD) docker compose up -d --build`。docker-compose.yml 设了 `pull_policy: build`，普通的 `docker compose up -d` 也会重新构建镜像（有构建缓存时很快；0.8.0 之前它重启的是旧镜像）；`docker compose build --pull` 顺带更新基础镜像。然后 `docker compose exec cuemem cuemem doctor`。
- **单个容器**：`docker build --build-arg CUEMEM_BUILD=$(git rev-parse --short=12 HEAD) -t cuemem .`，再删掉容器、用同样的 `-v cuemem-data:/data`（与 `--stop-timeout 90`）重新创建。
- **pip**：`pip install -U --force-reinstall "cuemem[ui,local] @ git+https://github.com/FlickYan/cuemem@vX.Y.Z"`（可选依赖按需），或者有了标签之后固定在 `@v0.10.0` 这样的标签上。版本号没变时 pip 不重装 git 地址，同一个版本号的两个提交之间普通的 `-U` 什么都不做，`--force-reinstall` 才行。加 `--no-deps` 时不管依赖的变化，依赖变了时不要加。
- **源码仓库**：`git pull && uv sync --locked`。
- **qdrant-client**：镜像与 `uv sync --locked` 装的是 qdrant-client 1.19.1（D-077 把锁文件改回了它）。不按锁文件的 pip 安装解析 `>=1.19.1`，可能装到 1.20，它的本地模式读回已存的点的顺序不同：重启之后，本地向量库在分数完全相同的几条（例如存了两遍的同一段文字）里给出的可能不是写入它们的那个进程给出的那几条。要与镜像的行为相同，固定 `qdrant-client==1.19.1`。

### 备份与恢复

- **要留的**（在数据目录里，源码仓库里是 `data/`）：`cuemem.sqlite` 连同它的 `-wal` 与 `-shm`（原始日志与派生记忆）、`ledger.sqlite`、`media/`（原图）与 `qdrant/`（或 Qdrant 服务端的存储）；`claude_memory.sqlite` 连同它的 `-wal` 与 `-shm`（只在用了 Claude memory tool 的集成时有：Claude 写的 `/memories` 文件；它不在 `cuemem export` 里，也不能从日志重建）；`cache/` 可留可不留（能重建，但要花请求）。恢复用不着 `runs/`、`media/.journal/` 与 `cuemem.sqlite.lock`。
- **怎么备份**：停掉 `cuemem serve` 再复制整个数据目录，或者每个 SQLite 文件（`cuemem.sqlite`、`ledger.sqlite`，有的话还有 `claude_memory.sqlite`）用 `sqlite3 FILE ".backup DEST"`（或 Python 的 `sqlite3.Connection.backup`）。从不 `cp` 一个正在用、不带 `-wal` 的 `.sqlite`：用 WAL 时最近提交的还在 `-wal` 文件里。Qdrant 服务端的存储只在停掉 Qdrant 服务端时才复制；否则不带它，恢复之后用 `cuemem reindex --all` 重建向量（向量缓存是热的时候不花钱）。
- **用 Docker / compose 时**：镜像里的数据目录是 `/data/data`（`CUEMEM_HOME=/data`），里面是 `cuemem.sqlite`、`ledger.sqlite`、`claude_memory.sqlite`、`media/` 与 `cache/`；用不着 `/data/runs`。镜像里有 Python，没有 `sqlite3` 命令。
  - 最简单的，停掉 cuemem 再备份：`docker compose stop cuemem && docker compose cp cuemem:/data/data ./cuemem-backup && docker compose start cuemem`（`docker compose cp` 对停着的容器也能用）。各个数据库自己的 `-wal` 与 `-shm` 都带着，`cache/` 也带着，之后 reindex 不发向量请求。
  - 运行中备份（跳过不存在的文件，因为连上去会建一个空的；带上 `cache/embed.sqlite`，之后 reindex 不发向量请求；先复制数据库、再复制 `media/`）：

    ```bash
    docker compose exec -T cuemem python - <<'EOF'
    import pathlib, shutil, sqlite3
    data, out = pathlib.Path("/data/data"), pathlib.Path("/data/backup")
    for name in ("cuemem.sqlite", "ledger.sqlite", "claude_memory.sqlite", "cache/embed.sqlite"):
        if (data / name).exists():  # sqlite3.connect would create an empty file
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(out / name) as copy:
                sqlite3.connect(data / name).backup(copy)
    if (data / "media").exists():  # the originals, after the databases
        shutil.copytree(data / "media", out / "media", dirs_exist_ok=True)
    EOF
    docker compose cp cuemem:/data/backup ./cuemem-backup
    ```

  - 向量：qdrant 服务运行时不要复制 `qdrant-storage` 卷；要么连它也停掉，要么不带向量、恢复之后重建。
  - 恢复：`docker compose stop cuemem`；`docker compose run --rm --user 0 --entrypoint sh cuemem -c 'rm -f /data/data/*.sqlite-wal /data/data/*.sqlite-shm /data/data/cache/*.sqlite-wal /data/data/cache/*.sqlite-shm'`（留着的 WAL 会被重放到放回的副本上）；`docker compose cp ./cuemem-backup/. cuemem:/data/data/`；`docker compose run --rm --user 0 --entrypoint chown cuemem -R cuemem /data/data`（复制进去的文件属于 root，镜像以 uid 1000 运行）；再 `docker compose run --rm cuemem doctor --vectors` 与 `docker compose run --rm cuemem reindex --all`，然后 `docker compose start cuemem`。这些命令是照着镜像与 compose 文件写的，没有在运行中的 compose 上跑过；在你的部署上先核对一次。
- **恢复**：停掉 `cuemem serve`，先放回 SQLite 文件，再放回 `media/`，`qdrant/` 可选；然后跑 `cuemem doctor --vectors` 与 `cuemem reindex --all`。放回 `.backup` 的副本之前，先删掉数据目录里留着的 `cuemem.sqlite-wal` / `-shm`、`ledger.sqlite-wal` / `-shm` 与 `claude_memory.sqlite-wal` / `-shm`：serve 崩溃时会留下，SQLite 会把那个不相干的 WAL 重放到放回的文件上。停机时复制的整个目录连同它自己的 `-wal` 与 `-shm` 一起放回。SQLite 与 Qdrant 不是同一时刻的备份、或者向量库丢了（检索什么都没有、`get_all` 仍列得出）时，都这样补。按空间的 `cuemem export` 是可以带走的另一种做法，它带着原始日志与原图，不带向量，也不带 Claude memory tool 的文件。
