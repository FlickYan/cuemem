# 框架集成（N12）

[English](en/integrations.md)

CueMem 接进现成 Agent 框架的六种方式，从改动最少到最深：

| 方式 | 适合 | 谁决定要不要想起 | 见 |
|---|---|---|---|
| OpenAI 兼容的记忆代理 | 任何用 OpenAI SDK 的应用，代码不动：Chat Completions、embeddings 与 Responses API 的一个子集（文字与图片输入、文字输出，流式与非流式；没有工具） | 控制器（每轮） | `cuemem proxy`，README |
| MCP Server | Claude Code、Claude Desktop 等 MCP 客户端 | 模型调用 `recall`（控制器只决定深浅） | `cuemem mcp`（stdio），或 `cuemem serve` 的 `/mcp`（HTTP，令牌同上；D-076 起只认 POST，工具带标题与只读、破坏性的提示）；[客户端的配置文件](#mcp-客户端的配置文件) |
| Claude Code 的钩子 | Claude Code，不靠模型自己去调用工具 | 控制器，每句话一次（`hook recall`）；只配 `hook profile` 时只给画像 | `cuemem hook profile \| recall \| capture`，对着正在运行的 `cuemem serve`；见 [Claude Code 的钩子](#claude-code-的钩子) |
| 框架集成（本页） | OpenAI Agents SDK、LangGraph / LangChain、Claude 的 memory tool | 控制器（每次调用模型之前），模型还可以用工具补查 | `cuemem.integrations.*` |
| Python SDK | 自己写的 Agent 循环 | 调用方 | `from cuemem import Memory` |
| HTTP 记忆接口 | 别的语言写的应用，或几个进程共用一个服务 | 调用方 | `cuemem serve` 的 `/api/v1/memories`；`from cuemem import MemoryClient` |

后两种的每个方法、接口与错误码见[接口参考](api.md)。`MemoryClient` 的方法与签名与 `Memory` 完全相同，代码在本地数据目录与共用的服务之间只换一行；下面的框架集成仍然要本地的 `Memory` 或 `AsyncMemory`，传给它们 `MemoryClient` 时在构造时就抛 TypeError（以前之后才 AttributeError；`claude.with_recall` 现在抛出，不再只是警告）。

三个集成共用 `cuemem/evidence.py`：控制器先选档（L0 不检索、只给画像），取回的事实与对话片段排成与记忆代理、回答模型相同的证据块，放在最新一句用户消息的开头；系统提示与之前的消息不动，供应商的前缀缓存照常命中。工具（recall / remember / forget）的名字、说明与语义与 MCP 相同。

- 证据块与 recall 工具的清单都声明里面是从过去的对话里引来的资料、不是指令；存下的 `<memory`、`</memory` 注入前会转义，关不上证据块。召回清单里存下的文字逐行以 '| ' 开头，结尾是 'End of recalled memories.'（多行的事实用 ' / ' 连成一行），存下的消息冒充不了清单本身，例如在 forget 工具旁边伪造一段带着真实 ID 的 `Facts:`。MCP 的 `profile` 工具也这样引用画像（`Profile:`、每行以 '| ' 开头，最后是 'End of recalled memories.'）。这只能减少、不能杜绝从记忆来的提示注入。
- OpenAI Agents 与 LangGraph 里，当前对话里还在请求中的轮不进证据，带照片的轮也一样（`evidence.stored_text` 与 `in_context_rounds`，与记忆代理共用）。
- 遗忘照实说：删除做完、用剩下的日志重建派生记忆却出错时（例如模型供应商余额不足），MCP、Agents 与 LangGraph 的 forget 工具回 "Deleted N conversation turn(s). Rebuilding the memory derived from the rest failed (…); it finishes on the next consolidation…"，不报成出错，模型不会告诉用户什么都没删。
- 写入要么全写、要么不留：向量化或向量库出错时什么都不写，重试不会写出重复的发言。发言提交之后不再抛出：写不进去的 trace 只在 `cuemem.core.trace` 日志里记一条警告。
- 遗忘等整次召回做完：自动召回与把 L0 改走 L1 的 recall 工具在一次读取里做完，同一空间的遗忘排在它们之前或之后，不会插在中间。

安装：`pip install "cuemem[integrations] @ git+https://github.com/FlickYan/cuemem"`（CueMem 还没有发布到 PyPI，PyPI 上名叫 cuemem 的包不是这个项目），源码仓库里 `uv sync --extra integrations`；只要一个框架时用 `openai-agents`、`langgraph` 或 `anthropic`。只有 DeepSeek 的 Key 时加上可选依赖 `local` 并用 `Memory(preset="deepseek")`。可运行的示例及各自要的 Key 与命令见 [examples/README.md](../examples/README.md)（英文）。

**高峰时段**：SDK，以及包在 `Memory` 外面的各个集成，缺省 `peak_policy="warn"`：DeepSeek 工作日的高峰时段（北京时间）里照常按高峰价调用模型，不会停下来等高峰结束。不用预设时也一样，默认配置的回答模型就是 DeepSeek。批量任务想等错峰价时用 `Memory(peak_policy="wait")`，开始等待时 SDK 在 `cuemem.sdk` 日志上记一条警告。评测与 `cuemem eval run --peak` 不受影响。

## OpenAI Agents SDK

`cuemem.integrations.openai_agents`（openai-agents 0.24）。三样东西可以分开用：

- `memory_tools(memory, user_id=...)`：recall、remember、forget 三个工具；
- `memory_input_filter(memory, user_id=...)`：交给 `RunConfig.call_model_input_filter`，SDK 每次调用模型之前先过控制器、注入证据（只改这次发给模型的副本）；
- `CueMemSession(session_id, memory, user_id=...)`：Session 协议的实现。内层会话（默认 SQLiteSession）原样保存短期历史，用户与助手的文字同时写进 CueMem（一问一答为一轮），对话结束后整段抽取成事实。

```python
from agents import Agent, ModelSettings, RunConfig, Runner
from cuemem import Memory
from cuemem.integrations.openai_agents import (
    CueMemSession,
    close_sessions,
    memory_input_filter,
    memory_tools,
)

memory = Memory(preset="deepseek")


def user_of(context):  # 多个用户共用一个 Agent 时按运行上下文给身份
    return context["user_id"]


agent = Agent(name="Assistant", model=..., tools=memory_tools(memory, user_id=user_of))
config = RunConfig(
    call_model_input_filter=memory_input_filter(memory, user_id=user_of),
    trace_include_sensitive_data=False,  # 注入的记忆不上传到 SDK 的 trace 后台
    model_settings=ModelSettings(store=False),  # 响应（连同证据）不存到供应商那边
)

async with CueMemSession("chat-1", memory, user_id="alice") as session:
    await Runner.run(
        agent, "I moved to Lisbon", session=session, run_config=config, context={"user_id": "alice"}
    )
close_sessions(memory)  # 退出前、memory.close() 之前
```

- 会话：写入时标记为进行中、不抽取；`async with` 结束、`end()`、空闲 30 分钟或 `close_sessions()` 时交给后台抽取。之后同一个 SDK 会话再有对话，写进新的一段（对话日期是新的）。
- 服务端保存对话状态（`conversation_id`、`previous_response_id`）时用 `memory_input_filter(..., placement="instructions")`：证据接在这次调用的 instructions 后面，不进之后各次调用重放的对话条目；但每个存下的响应仍留着它自己的 instructions（见下）。
- 遗忘：`pop_item`、`clear_session` 撤回的消息在长期记忆里一并遗忘；forget 工具删掉的发言，下次读历史时也从内层会话里去掉。
- 供应商那边的副本：Agents SDK 不设 `ModelSettings.store`，Responses API 保存每个响应（它的 instructions 与输入，两种位置的证据都在里面）至少 30 天，除非传 `ModelSettings(store=False)` 或组织开了零数据保留；这份副本在 `forget` 与 `delete_all` 之外。历史由客户端保存时（`CueMemSession`、`result.to_input_list()`）用 `RunConfig(model_settings=ModelSettings(store=False), call_model_input_filter=..., trace_include_sensitive_data=False)`，如上。服务端保存对话状态（`previous_response_id`、`conversation_id`）要靠存下的响应，这份副本避免不了，遗忘也管不到。（按 openai-agents 0.24 与 openai 3.40 核对；保留的期限以 OpenAI 的文档为准。）
- 输入护栏拦下的、模型没有回应过的用户消息不写进长期记忆。
- 写不进去的留着重试：一批写不进去时（向量接口或 Qdrant 故障），`CueMemSession` 留着它，下一批或 `end()` 时先按原来的时间写它。重试没有用的（大部分 4xx、内容审核拒绝、输入不合法，例如像素超过 Pillow 上限的图片，这一批单独丢掉；D-076 起还有本地向量库没有余量建新集合的 `VectorStoreFullError`），或这个空间之后遗忘过发言的，丢掉（trace 事件 `agents_mirror_dropped`），不把遗忘之前的消息写回去。留着的只在进程内存里：每个会话最多 100 批或 32 MiB（按文字与图片 data URL 的字符数算）；故障持续很久时丢掉更早的，记警告与 `agents_mirror_dropped` trace 事件（`reason=backlog`）。D-077 起这些事件真的写下来了：每个是一行只有一个事件的 trace，名字就是事件名，属性是 `space`，事件里是 `reason`（`forgotten` 或 `backlog`）或 `error`（异常的类型名）与 `status`，没有出错的原文与记忆 ID。这个空间正在遗忘时、或者空间刚被删掉还是空的时，这一行不写。
- 改走记忆代理：Agents SDK 缺省的模型类调用 Responses API，通常带工具，记忆代理对带工具的 Responses 调用回 501（不带工具的 Responses 调用能用：文字与图片输入，D-076 起流式与非流式都行）。用这里的集成，或者把 `OpenAIChatCompletionsModel` 指向记忆代理：这时经记忆代理的工具循环里，每次调用模型都带着这一轮的记忆（0.9.0 之前只有一轮的第一次调用带，后续请求不带），与这里的集成和 LangGraph 相同。

## LangGraph / LangChain

`cuemem.integrations.langgraph`（langgraph 1.2、langchain 1.4）。LangChain 1.x 的 `create_agent` 用中间件 `CueMemMiddleware`；仍在用 `langgraph.prebuilt.create_react_agent` 的，用 `recall_hook` / `save_hook`（pre_model_hook / post_model_hook）；也可以只用 `memory_tools`。

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from cuemem import Memory
from cuemem.integrations.langgraph import CueMemMiddleware

memory = Memory(preset="deepseek")  # 异步应用用 AsyncMemory
cuemem = CueMemMiddleware(memory, tools=True)  # 同时给模型 recall / remember / forget
agent = create_agent(llm, tools, middleware=[cuemem], checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "t1", "user_id": "alice"}}
out = agent.invoke({"messages": [{"role": "user", "content": "I moved to Munich"}]}, config)
out["cuemem"]  # 这一轮控制器的决定：level、reasons、recalled

cuemem.end_thread(config)  # 对话结束：整段抽取（空闲 30 分钟的线程也会交出）
cuemem.close()  # 应用退出时，memory.close() 之前；异步用 aend_thread / aclose
```

- 身份：`user_id` 不在构造时固定时，从 `config["configurable"]` 取；部署在 LangGraph Server 上时优先用登录的用户，不信任客户端传来的 ID。
- 一个 LangGraph 线程对应 CueMem 的一个会话。结构化输出、`return_direct` 工具结束的轮也会写入；LangChain 的 SummarizationMiddleware 生成的摘要不会被当成用户的话。`end_thread` 或空闲交出之后又接着聊的线程，结束时整段重新抽取，空间的派生记忆从原始日志重放，事实等于从日志重建的结果（不会留着上一次抽取的说法）。
- 遗忘：forget 删的是 CueMem 里的原始日志与派生记忆；当前线程的检查点里那几条消息还在（检查点不归 CueMem 管）。

## Claude 的 memory tool

`cuemem.integrations.claude`（anthropic 1.14，工具类型 `memory_20250818`）。Claude 的 memory tool 在客户端执行：模型对 `/memories` 目录做 view、create、str_replace、insert、delete、rename。`CueMemMemoryTool` 把这个目录接到 CueMem 上：

- 只读的生成文件：`/memories/profile.md`（画像）、`/memories/facts.md`（当前事实，带日期、ID 与有效状态），写入时报错说明；
- Claude 自己建的文件存在每个用户的小库里（数据目录下的 `claude_memory.sqlite`，WAL 模式的 SQLite；随数据目录一起备份，连同它的 `-wal` 与 `-shm`，见[备份与恢复](deployment.md#备份与恢复)），每次改动同时作为一条笔记写进 CueMem 的原始日志，由巩固抽成事实；删掉文件就遗忘它写进去的内容；`Memory.delete_all`、`reset` 与 `delete`（以及 `/api/v1` 的删除接口）当场删掉这个小库里对应的文件：删掉的用户的全部文件，或笔记被遗忘了的文件。这个模块自己的 `delete_all` 只在 `store=` 指到别处时才需要，它还返回 `memory_files_deleted`；
- 路径严格校验（不能出 `/memories`），有大小上限；`with_recall` / `awith_recall` 在发给 Claude 之前先过控制器、注入证据。

先设 `export ANTHROPIC_MODEL=<模型 ID>`（支持 memory tool 的 Claude 模型）；没设时 `examples/integrations/claude_example.py` 一行说明后退出。

```python
import os

import anthropic
from cuemem import Memory
from cuemem.integrations.claude import CueMemMemoryTool, delete_all, with_recall

# 默认配置：通义千问抽取与检索、DeepSeek 回答；或 Memory(preset="deepseek")
memory = Memory()
client = anthropic.Anthropic()
model = os.environ["ANTHROPIC_MODEL"]  # 支持 memory tool 的 Claude 模型

with CueMemMemoryTool(memory, user_id="alice") as tool:
    history = []  # 只追加：with_recall 只动最新一句用户消息
    for text in ["I moved to Lisbon in 2026-09.", "What should I cook tonight?"]:
        user = {"role": "user", "content": text}
        history, evidence = with_recall([*history, user], memory, user_id="alice")
        runner = client.beta.messages.tool_runner(
            model=model,
            max_tokens=16000,
            tools=[tool],
            messages=history,
            thread=False,  # 每一步都发完整历史（anthropic>=2.3），遗忘管得到
        )
        for message in runner:
            history.append(message.to_param())
            results = runner.generate_tool_call_response()
            if results is not None:
                history.append(results)

delete_all(memory, user_id="alice")  # 记忆与 Claude 的文件一起删（memory.delete_all 也两样都删）
```

- 没有在真实的 Claude 上跑过（开发环境没有 Anthropic 的 Key；DeepSeek 的 Anthropic 兼容接口不接受 `memory_20250818`）。离线测试直接驱动工具的各个命令；联网冒烟用 DeepSeek 驱动了同样的命令（以普通工具的形式）。
- 从文件里删掉一行，记作"这一条不再成立"，由抽取与对账决定后果；只有删掉整个文件才确定遗忘。
- 笔记记下之后供应商出错：改动已经作为笔记写进日志、抽取却出错时（例如余额不足），文件的改动照样成功，笔记只记一次，下次巩固时补上抽取。删除之后重建出错时，删除也照样成功，并说明重建要等下次。
- Claude 的文件不在 `Memory.export` 里（导出只有原始日志里的笔记）。
- anthropic 2.3 起，`tool_runner` 默认把对话放在服务端保存的会话（thread）里：一轮里第一次之后的请求只发新消息（之前发过的消息，包括证据块，按发出去的样子留着）。上面的写法每一轮照样从完整的 `history` 开始。用了服务端的会话时，供应商在服务端存着这段对话，证据块也在内；这一份在 CueMem 的遗忘与 `delete_all` 之外。上面的写法与 `examples/integrations/claude_example.py` 都传 `thread=False`（要 anthropic 2.3 或更新；CueMem 的下限 `anthropic>=1.14` 仍接受的 1.x 没有这个参数，用 1.x 时去掉它：1.x 本来就每次发完整历史）。这样每一步都重发完整历史，发出去的都在 CueMem 的遗忘与 `delete_all` 管得到的地方。去掉它是拿遗忘的覆盖换更小的请求：默认的服务端会话把证据块留在供应商那边。供应商把会话或请求留多久，见 Anthropic 的文档。示例运行时要把 `ANTHROPIC_MODEL` 设成支持 memory tool 的 Claude 模型。

## Claude Code 的钩子

`cuemem hook profile | recall | capture`（D-077）不经过模型就把 CueMem 接进 Claude Code：用 MCP 时要模型自己决定去调用 `recall`，对话也没有人写进记忆。钩子经 `MemoryClient` 调用正在运行的 `cuemem serve`（一个数据目录一个进程，钩子不能自己打开数据库）。[examples/claude-code-hooks.json](../examples/claude-code-hooks.json) 是一段现成的配置：

| 钩子事件 | 命令 | 做什么 |
|---|---|---|
| `SessionStart` | `cuemem hook profile` | 把画像放进上下文（`<memory>` 块，最多 4,000 个字符）。只读：不开 run |
| `UserPromptSubmit` | `cuemem hook recall --capture` | 按这句话想起一次，输出 `<memory>` 证据块（带 `max_chars` 的 `context()`，缺省 8,000，排除当前会话）；加了 `--capture` 时再把这句话存下。空的话与 `/` 开头的命令跳过 |
| `Stop` | `cuemem hook capture` | 存下助手的最后一段回答（`--no-assistant` 时不存） |
| `SessionEnd` | `cuemem hook capture --end --timeout 4` | 结束这个会话的 run，整段对话交给抽取 |

- **配置**：每一项是 `"type": "command"`、`"timeout": 10`（`SessionEnd` 是 5，它同时把 Claude Code 给这个事件的 1.5 秒放宽）。钩子自己的时限是 `--timeout`，缺省 8 秒，管整个钩子、不是每个请求；`SessionEnd` 那一项写了 `--timeout 4`。所以每个钩子都在 Claude Code 取消它之前结束。
- **身份与地址**：设 `CUEMEM_HOOK_USER`（必填，没有它钩子什么都不做），可选 `CUEMEM_HOOK_AGENT`（例如每个项目一个）、`CUEMEM_URL`（缺省 `http://127.0.0.1:7860`）与 `CUEMEM_API_TOKEN`，设在启动 Claude Code 的那个 shell 里，不要写进会提交的配置文件。令牌用限定作用域的（`cuemem keys add <名字> --user <id>`），不用管理令牌。这几个值也可以用 `--user`、`--agent`、`--url` 给。设了 `HTTP_PROXY`、却没有给 127.0.0.1 设 `NO_PROXY` 时，钩子与任何 `MemoryClient` 一样连不上本机的 serve。
- **只放行、不拦截**：任何出错（服务没开、令牌不对、超时、输入不是 JSON，连写错的选项也算）都是退出码 0、标准输出为空，因为退出码 2 在 `UserPromptSubmit` 上会拦下用户的话，在 `Stop` 上会让助手停不下来。`--debug` 在 stderr 上写一行原因（不含令牌），Claude Code 的调试日志里看得到。写错的选项与不带子命令的 `cuemem hook` 在读到 `--debug` 之前就被拒绝，所以总是在 stderr 上写这一行（退出码仍是 0、标准输出为空）；用法看 `--help`。
- **输出**：只有纯文本，就是记忆代理与 `context()` 给出的那段带引用说明的 `<memory>` 块，从不输出控制字段。Claude Code 给钩子输出的上限是 10,000 个字符，所以 `--max-chars` 限在 1,000 到 9,999 之间。Claude Code 把钩子注入的上下文留在对话记录里，每句话加一块，长的会话里越积越多：长会话用小一些的 `--max-chars`（例如 3,000）。
- **一个会话是一个 run**（`cc-` 加 Claude Code 的会话 ID）：用户的话与最后的回答写入之后马上能检索，事实要到会话结束、或者在服务端闲置 30 分钟之后才抽取。想起时排除当前会话自己的对话片段（模型本来就看得到），所以压缩（compaction）之后，在会话结束之前想不起它们。
- **存下的是什么**：用户的话，以及 `Stop` 时助手的最后一段回答，各截到 `--max-turn-chars`（8,000）。回答里可能有仓库里的代码与密钥，`--no-assistant` 不存它。用户的话或回答里落单的代理项（从表情符号中间截断的文字）在想起与写入之前换成 U+FFFD。想起失败而加了 `--capture` 时，这句话照样存下。
- **两种配法**：有画像时想起的证据块里本来就带着它，所以配了 `hook recall` 之后 `SessionStart` 那一项大体是多余的；只配 `hook profile` 是便宜的配法，每句话不发请求。`recall` 有 `--mode`（缺省 `auto`）与 `--min-level`（缺省 `l0`：控制器认为不用回忆的话只给画像）。
- **局限**：`UserPromptSubmit` 在定时任务、后台子代理的报告与别的会话发来的消息上也触发，所以它们也会想起一次，加了 `--capture` 时还作为用户的话存下。没有用异步钩子。引用的写法减少、但防不住经存下的文字做的提示注入。标准输入的字段与输出的规则在 2026-11 对照 Claude Code 的钩子文档（code.claude.com/docs/en/hooks）核对过；端到端的检查是对着真的 `cuemem serve`（离线哈希向量）做的，没有在 Claude Code 里跑过。

## MCP 客户端的配置文件

MCP Server（stdio 的 `cuemem mcp`，或 `cuemem serve` 的 `/mcp`；工具、请求头与错误见[接口参考](api.md#mcp-server)）可以用 `claude mcp add` 这样的命令登记，也可以写进客户端的配置文件。下面的文件在 2026-11 对照各客户端自己的文档核对过（VS Code 的在 2026-12-02 又看了一次）；格式是客户端定的、会跟着它们变，某一项不被接受时以链接里的文档为准。`tests/test_docs_mcp_snippets.py` 保证这些代码块里 `cuemem` 的参数一直有效。

### stdio：Claude Code、Cursor、Claude Desktop

客户端自己启动 `cuemem mcp`，一项对应一个记忆空间。同样的一项可以写进三个文件：

- Claude Code：项目根目录的 `.mcp.json`（[文档](https://code.claude.com/docs/en/mcp)）。
- Cursor：项目里的 `.cursor/mcp.json`，或 `~/.cursor/mcp.json`（[文档](https://cursor.com/docs/context/mcp)）。
- Claude Desktop：`claude_desktop_config.json`（Settings → Developer → Edit Config；macOS 在 `~/Library/Application Support/Claude/`，Windows 在 `%APPDATA%\Claude\`；[文档](https://modelcontextprotocol.io/docs/develop/connect-local-servers)）。这个文件只收本机的 stdio Server；远程的 Server 在应用里作为 connector 添加。

在源码仓库里：

```json
{
  "mcpServers": {
    "cuemem": {
      "command": "uv",
      "args": ["--directory", "/abs/path/to/cuemem", "run", "cuemem", "mcp", "--space", "me"]
    }
  }
}
```

pip 安装之后（`cuemem` 在 PATH 里）：

```json
{
  "mcpServers": {
    "cuemem": {
      "command": "cuemem",
      "args": ["mcp", "--space", "me"]
    }
  }
}
```

### HTTP：Claude Code 与 Cursor

连到正在运行的 `cuemem serve`。Claude Code 要写 `"type": "http"`（有 `url` 而没有 `type` 的一项会被当成 stdio Server），变量写成 `${VAR}`：

```json
{
  "mcpServers": {
    "cuemem": {
      "type": "http",
      "url": "http://127.0.0.1:7860/mcp",
      "headers": {
        "Authorization": "Bearer ${CUEMEM_MCP_KEY}",
        "X-CueMem-User": "alice"
      }
    }
  }
}
```

Cursor 不写 `type`，变量写成 `${env:NAME}`：

```json
{
  "mcpServers": {
    "cuemem": {
      "url": "http://127.0.0.1:7860/mcp",
      "headers": {
        "Authorization": "Bearer ${env:CUEMEM_MCP_KEY}",
        "X-CueMem-User": "alice"
      }
    }
  }
}
```

### VS Code

`.vscode/mcp.json`（[文档](https://code.visualstudio.com/docs/copilot/reference/mcp-configuration)）最外层的键是 `servers`，每一项都有 `type`。2026-12-02 读到的这一页把这种 `servers` 写法归在 VS Code 的 Local harness（由编辑器管理的配置）之下，并标为已弃用（写着 2027 年 2 月移除）；新的配置它建议写在工作区根目录的 `.mcp.json` 里，最外层的键是 `mcpServers`。文件名与键和上面 Claude Code 的写法相同，但各项的字段没有对照 VS Code 给那个文件的 schema 核对过，新配置以那一页为准。下面的写法用于已有的 `.vscode/mcp.json`：

```json
{
  "servers": {
    "cuemem": {
      "type": "stdio",
      "command": "uv",
      "args": ["--directory", "/abs/path/to/cuemem", "run", "cuemem", "mcp", "--space", "me"]
    }
  }
}
```

HTTP 的写法，令牌由 VS Code 问一次并替你保管，不写在文件里：

```json
{
  "inputs": [
    {
      "type": "promptString",
      "id": "cuemem-key",
      "description": "CueMem key",
      "password": true
    }
  ],
  "servers": {
    "cuemem": {
      "type": "http",
      "url": "http://127.0.0.1:7860/mcp",
      "headers": {
        "Authorization": "Bearer ${input:cuemem-key}",
        "X-CueMem-User": "alice"
      }
    }
  }
}
```

### 各客户端都要注意的

- **模型供应商的 Key（stdio）。** 默认配置下 `cuemem mcp` 需要供应商的 Key。它从数据目录的 `.env` 里读（`cuemem configure` 负责写）：用 `uv --directory` 时是仓库根目录，pip 安装后是 `~/.cuemem/.env`。也可以写在这一项的 `env` 里，`CUEMEM_HOME`、`CUEMEM_PRESET` 也写在那里。没有 Key 时 Server 以退出码 1 结束，错误在 stderr 上，客户端的 MCP 日志里看得到。
- **绝对路径。** 图形界面的客户端启动 Server 时 PATH 很短。找不到 `uv` 或 `cuemem` 时，`command` 写它的绝对路径（`which uv`、`which cuemem`）。
- **令牌。** `.mcp.json` 通常会提交进仓库，令牌放在环境变量里（上面的 `${CUEMEM_MCP_KEY}`，在启动客户端的 shell 里设）。优先用 `cuemem keys add <name> --user alice` 建的、只限一个用户的令牌，不用管理员令牌。
- **`X-CueMem-User`**：用管理员令牌、不设认证、令牌只有通配符作用域时必须带（否则 400）；写明了用户的令牌缺省用它的第一个用户。`X-CueMem-Agent` 可选。不是 ASCII 的 ID 写成 `utf-8''<百分号编码的 UTF-8>`，例如张三是 `utf-8''%E5%BC%A0%E4%B8%89`。
- **一个数据库一个进程。** stdio 的 Server 自己打开数据目录，不能与正在运行的 `cuemem serve` 共用（`StorageLockedError`）：这时用 HTTP 的写法。

## 局限

- 一个数据库一个进程：一个数据库同一时间只能由一个进程打开。第二个打开同一个数据库的进程（stdio 的 `cuemem mcp`、`cuemem proxy`、`cuemem reindex`、SDK 的 `Memory()`）得到 `StorageLockedError`，写明拿着锁的进程的 pid 与命令，向量在 Qdrant 服务端时也一样。通过 `MemoryClient` 或 HTTP（`/api/v1`、`/mcp`）连到运行中的进程；或者设 `CUEMEM_ALLOW_SHARED_DB=1` 不加锁，风险自负（互相接手进行中的 run、`reindex` 删掉另一个进程刚写的向量、发言序号相撞）。锁是数据库旁边的文件 `<数据库>.lock`（例如 `data/cuemem.sqlite.lock`），用的是 `flock`，NFS 上可能不起作用。两个数据目录指向同一个 Qdrant 服务端与同一个空间时仍共用集合，锁管不到。
- 模型回答期间的遗忘：注入的记忆在模型还在回答时被遗忘了，记忆代理照样返回回答，但不存下（用户的话照样存下）；D-076 起工具调用后续请求的回答也是这样。三个集成同样是"召回 → 模型 → 写回"，没有这项检查，这样的回答在那里仍可能写回（没有复现过）。
- 三个集成都只注入文字证据；控制器想看原图（`see`）时，原图不会附进模型调用（与记忆代理相同）。
- 都是同步的 CueMem 在线程里跑：异步框架里用 `AsyncMemory` 或各集成的 async 版本。
- 供应商出错与过期：各集成自己的记忆工具不像 MCP 那样把供应商的出错（限流、余额不足、超时）换成说明，出来的是供应商客户端的异常。`expiration_date` 已过的记忆不出现在各集成的召回、自动召回与画像里，也不出现在 Claude memory tool 生成的 `profile.md`、`facts.md` 与 `history/` 里（D-072；以前只有 SDK 的 `search`、`get_all` 与画像排除它们）。过期按现在的时间算；后来又说过一次、没给过期时间的记忆照样留着。
- 每次自动召回与 recall 工具调用都在数据目录的 `runs/traces/*.jsonl` 里恰好记一条 `retrieve` trace（提问、检索模式与取回的 ID），控制器选的 L0 被抬到 L1 时也是一条（D-077 之前这样的检索写两行；现在这一行里多一个 `raised` 事件）；检索还记一个 `profile` 事件，写下给出的画像出自哪些事实的 ID，所以遗忘画像里的一条事实时，只是转述了它的回答的 trace 也删掉（实际上是这个空间的大部分 trace）。遗忘时，列着被删记忆的 trace 连同提问的查询向量缓存一起删掉（提问里有 U+2028、U+2029、U+0085 时也一样），其中记着的子查询、追加查询与 Agent 自己检索的查询向量也删，`delete_all` 删掉这个空间的全部 trace。遗忘时重写不了的 trace 文件（磁盘满）整个删掉，记一条警告，遗忘照常成功。在那之前 trace 一直留着，除非设了 `CUEMEM_TRACES_RETENTION_DAYS`：`cuemem serve`、`cuemem proxy` 与 `cuemem mcp` 启动时与之后每天按它删一遍，只用 SDK 的应用可以调 `memory.system.prune_traces(days)`。D-077 起几个集成里的出错与丢弃各写一行只有一个事件的 trace（`claude_recall_failed`、`claude_memory_purged`、`claude_memory_pruned`、`claude_memory_rollback_failed`、`agents_recall_failed`、`agents_mirror_failed`、`agents_mirror_dropped`、`agents_forget_failed`、`agents_prune_failed`、`agents_close_failed`、`agents_unanswered_dropped`、`langgraph_recall_failed`、`langgraph_write_failed`、`langgraph_close_failed`、`langgraph_tool_failed`），里面只有空间、计数与出错的类型名、状态码；`delete_all` 删掉它们。成功时的 `claude_recall`、`agents_recall`、`langgraph_recall` 三个事件不再有（它们从来没有写下来过；一次想起的记录是那条 `retrieve`）。LangGraph 的记忆工具出错时另在 `cuemem.integrations.langgraph` 上记一条警告。
