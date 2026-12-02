# 开源同类项目：对比与借鉴（N12）

[English](en/landscape.md)

> 两个用途：说清楚 CueMem 和 GitHub 上知名的同类项目（Mem0、Letta、Graphiti / Zep、Cognee、Supermemory……）比起来强在哪、缺什么；记录 N12 照着它们补了什么、刻意没照搬什么。论文层面的定位见[相关工作](related-work.md)，这里只看工程化的项目。
>
> 核对日期 2026-10-14。星数与许可证来自 GitHub API；接口细节来自各项目的 README 与源码。开发环境访问不到的官方文档站（docs.mem0.ai、docs.letta.com、help.getzep.com、supermemory.ai），内容来自搜索摘要，表里标了"（摘要）"；没能核实的写"未核实"。各家自己报告的分数用的回答模型、判分模型和提示词都不同，**不能**与本项目的数字直接比较（§4）。

## 1. 结论

- **研究部分在同类项目里少见**：把"要不要想起、想多深"做成可训练、可单独评测的控制器；双时间轴、失效而不删除；回答时取回原图再看一眼；方法事先冻结、在测试集上只做一遍的评测，外部基线（Mem0；N12 加上 Graphiti、LangMem、Cognee、A-MEM）在同样的模型与判分下对比。这些在下面的项目里大多没有，或者没有公开的消融。
- **N12 之前缺的是"能拿来用"的那一层**。用过 Mem0 的人第一反应是 `pip install` 之后三行代码，CueMem 当时做不到：
  - 配置文件放在仓库里、数据写在仓库目录下，pip 安装后跑不起来；
  - 模型只有 DeepSeek 与通义（向量还是通义的原生接口），没有 OpenAI、没有本地模型；
  - 只能通过命令行、HTTP 接口和 MCP 用，没有 Python SDK，也没有"改个 base_url 就接上"的方式；
  - 不能导出、导入，遗忘没有预演，抽取记什么不能按场景调整，没有容器镜像。
- **N12 照着主流项目把这一层补上了**（§5），同时保住 CueMem 自己的语义：事实不就地改写、检索先过控制器、遗忘走完整的级联。N12 之后的第二轮体检（D-069）又补上 Mem0 的其余接口（`metadata`、过期时间、`update()`、`reset()`）、HTTP 记忆接口与远程的 `MemoryClient`、限定作用域的令牌，以及记忆代理的 `/v1/embeddings` 与 `/v1/responses` 子集。第三轮（D-070）补上 Mem0 其余的写法（`update(text=)`、`show_expired`、配置写错时报错并给出改写提示）、`status()`、令牌之后的 HTTP 上的 MCP、带类型的 OpenAPI 约定与带类型的异步客户端，以及一个服务给很多用户用时的各种上限。之后几轮（D-071 到 D-075）补上的列在 §5 的末尾与 §7。
- 刻意没有照搬的：让 LLM 自己改记忆作为默认（Letta）、只增不改（Mem0 v3）、图数据库与二十几种向量库后端（§6）。

## 2. 同类项目一览

| 项目 | 星数 | 许可 | 记忆的形态 | 谁决定检索 | 知识更新 |
|---|---|---|---|---|---|
| [mem0ai/mem0](https://github.com/mem0ai/mem0) | 67.2k | Apache-2.0 | 抽取出的事实 + 实体链接（图只在付费平台上） | 应用调用 `search`；OpenAI 兼容的包装每轮自动检索 | v3（2026-04）只增不改，不再 UPDATE / DELETE |
| [letta-ai/letta](https://github.com/letta-ai/letta)（+ letta-code 3.6k） | 25.1k | Apache-2.0 | 常驻上下文的记忆块、归档记忆、对话记忆；Letta Code 用 git 管理记忆目录 | LLM 自己调工具 | LLM 改写记忆块；后台的 sleep-time 智能体整理 |
| [getzep/graphiti](https://github.com/getzep/graphiti)（zep 5.0k） | 31.7k | Apache-2.0 | 时序知识图谱：情景、实体、带有效期的事实边、社区 | 应用调用 `search`；MCP 工具 | 双时间轴，旧边失效而不删除 |
| [topoteretes/cognee](https://github.com/topoteretes/cognee) | 32.3k | Apache-2.0 | 知识图谱 + 向量，可配本体 | 应用调用 `recall`，规则路由选检索策略 | 矛盾检测开关（默认关） |
| [supermemoryai/supermemory](https://github.com/supermemoryai/supermemory) | 31.2k | MIT | 事实与文档，记忆之间有 updates / extends / derives 关系，静态与动态画像 | 应用、中间件、MCP，或改 base URL 的代理 | 新的取代旧的（`isLatest`），历史保留；临时事实自动过期 |
| [MemTensor/MemOS](https://github.com/MemTensor/MemOS) | 11.9k | Apache-2.0 | MemCube：明文、KV cache、LoRA、偏好记忆 | 应用调用 `search`（fast / fine 两档） | 自然语言反馈纠正 |
| [NevaMind-AI/memU](https://github.com/NevaMind-AI/memU) | 14.5k | 见仓库 | Markdown 技能"wiki" | 宿主 Agent 的指令文件 | 宿主 Agent 改写 |
| [Mirix-AI/MIRIX](https://github.com/Mirix-AI/MIRIX) | 3.5k | Apache-2.0 | 六类记忆，各由一个智能体管理（基于 Letta） | 应用调用 `retrieve_with_conversation` | 各记忆智能体改写 |
| [memodb-io/memobase](https://github.com/memodb-io/memobase) | 2.9k | Apache-2.0 | 结构化用户画像（主题 / 子主题）+ 事件时间线 | 总是注入（`context()`） | 画像槽位覆盖 |
| [langchain-ai/langmem](https://github.com/langchain-ai/langmem) | 1.7k | MIT | LangGraph store 里的自由文本或 Pydantic 记忆 | LLM 调工具，或后台管理器 | 管理器可以 insert / update / delete |
| [agiresearch/A-mem](https://github.com/agiresearch/A-mem) | 1.2k | MIT | Zettelkasten 笔记，新笔记会"演化"旧笔记 | 应用调用 `search` | LLM 改写相邻笔记 |
| [redis/agent-memory-server](https://github.com/redis/agent-memory-server) | 322 | 见仓库 | 会话工作记忆 → 后台提升为长期记忆 | LLM 调工具或注入提示 | 去重；`forget(policy, dry_run)` |
| **CueMem** | — | MIT | 不可变原始日志 + 派生的事实（双时间轴）、实体、摘要、画像、多粒度索引、原图 | **可训练的控制器**（L0 / L1 / L2，是否看原图），模型可再调工具补查 | 失效而不删除，分清"现实变了"与"说错了"（LLM 确认） |

2025–2026 年的几个变化值得注意：Mem0 v3 改成只增不改（GitHub [issue #4956](https://github.com/mem0ai/mem0/issues/4956) 反映矛盾的事实会堆积、检索不看新近），图记忆移到付费平台；Letta 的 Python 服务端移到 archive 分支，主力换成 TypeScript 的 Letta Code，Python 客户端标为弃用，Agent File 从 Letta Code 里去掉；Zep 社区版弃用，Graphiti 是开源内核；Cognee 新增 `remember / recall / improve / forget` 接口和可移植格式 COGX；Redis Agent Memory Server 的开源版移到 `V0/`，自称研究原型。

## 3. 能力对照

"未见"指在核对的源码与文档里没有找到，不代表一定没有。CueMem 一列按第十轮体检（D-077）之后的代码更新。

| 能力 | CueMem（N12 与几轮体检） | Mem0 | Letta | Graphiti / Zep | Cognee | Supermemory |
|---|---|---|---|---|---|---|
| Python SDK | `Memory` / `AsyncMemory`，方法名与调用方式照 Mem0（含 `update(text=)`、`reset`、`metadata`、filters 的运算与 `show_expired`），另有 `status()`；远程的 `MemoryClient` 连自己部署的 `cuemem serve`；带类型（`py.typed`） | `Memory` / `AsyncMemory`；`MemoryClient` 连托管平台 | 弃用（主力是 TS） | 全异步的 `Graphiti` | `remember` / `recall` 等 | `supermemory` 客户端 |
| 零代码接入 | OpenAI 兼容的 HTTP 代理（`/v1/chat/completions`，流式；`/v1/embeddings`；`/v1/responses` 的一个子集：文字与图片输入、文字输出、流式，没有工具） | 客户端包装（`Mem0().chat.completions.create`） | — | — | — | Memory Router（改 base URL；文档已重定向，现状未核实） |
| 每轮都检索吗 | 否：控制器先判断，L0 不检索（SDK 的 `search` 缺省不低于 L1） | 包装里每轮检索 | LLM 决定 | 应用决定 | 规则路由 | 每轮 |
| 知识更新 | 失效而不删除，版本链 `history()`；`update()` 在日志里记一句更正，取代原来那条 | v3 只增不改；`update()` 就地改写；`history()` | LLM 改写 | 失效而不删除 | 矛盾检测（默认关） | `isLatest` 版本链 |
| 两条时间轴 | 事件时间与记录时间分开回放：`valid_at`（那时现实中成立的）、`known_at`（系统那时相信的）；过期时间 `expiration_date`（召回、回答、记忆代理、MCP、画像、对话 Agent、各集成、浏览的接口与 `cuemem ask` 都排除，要了才给；`cuemem inspect` 标出来，`get`、`history` 与导出仍给出；可选：过期 N 天之后真的删掉） | 记录时间；过期时间 `expiration_date` | 未见 | 有：边上记 `valid_at` / `invalid_at` 与 `created_at` / `expired_at` | 未见 | 未见 |
| 图片 | 存原图、上下文感知描述、以图搜图、回答时再看原图 | 视觉模型转成文字（`enable_vision`） | 未见 | 不支持（文本与 JSON） | 视觉或转写模型（细节未核实） | OCR |
| 遗忘 | 删日志 + 重放，沿引用扩散，找没有引用的转述；**可预演**；批量删除（`delete_many`、`batch_delete`）；`reset()` | `delete` / `delete_all` / `reset`；过期时间 | 编辑记忆 | `remove_episode` | `forget` | `forget_matching(dry_run)` |
| 导出 / 导入 | `export` / `load`（原始日志 + 原图，派生记忆重建），可导入 Mem0 的导出与 ChatGPT、Claude 的数据导出（`cuemem import`） | 只在付费平台 | Agent File（已从 Letta Code 去掉） | 未见 | COGX，可导入 Mem0 / Zep / Letta | 未见 |
| 自定义抽取 | `consolidation.instructions` | `custom_instructions` | 记忆块的标签与上限 | Pydantic 实体 / 边类型、`custom_extraction_instructions` | 自定义数据模型、本体 | 未见 |
| 本地模型、不要 Key | 预设 `ollama` | Ollama、LM Studio、vLLM | 未核实 | Ollama 等兼容接口 | Ollama、llama.cpp，本地抽取器 | 本地模式 |
| 部署 | Docker 镜像、compose（+ Qdrant 服务端）、MCP（stdio，以及 HTTP 上的 `/mcp`）、HTTP（`/api` 与 Mem0 形状的 `/api/v1`）；管理令牌与限定作用域的令牌；请求的大小上限与闲置结束 | docker compose、托管平台、托管 MCP | `letta server` | REST、MCP 镜像 | Docker、云服务 | 本地模式、Docker、托管 MCP |
| 存储后端 | SQLite + Qdrant（本地或服务端） | 约 26 种向量库 | Postgres 等 | Neo4j、FalkorDB、Neptune | LanceDB、pgvector、Kuzu、Neo4j…… | 托管 / 本地 |
| 公开评测 | 测试集上只做一遍冻结的评测、方法事先冻结；三个基准、三种回答模型、消融、人工抽检、第二判分 | `memory-benchmarks` 仓库（平台版的模型未公开） | 博客 | 论文 | 自有评测 | 自有评测 |
| 其他语言 / 框架集成 | 只有 Python 的客户端；别的语言经 HTTP 的 `/api/v1`（TypeScript 的类型可以从它的 OpenAPI 快照生成，没有手写的客户端）、记忆代理与 MCP；OpenAI Agents SDK、LangGraph / LangChain、Claude 的 memory tool（[框架集成](integrations.md)） | TS、十几个框架 | TS、Vercel AI SDK | 十几个框架 | TS、Rust、Claude Code 插件 | TS、Vercel AI SDK 中间件、多个框架 |

## 4. 分数：各家公开的（不能直接比较）与同一协议下的

下面是各家**自己报告**的数字。回答模型从 gpt-4o-mini 到 GPT-5、Gemini-3 不等，判分模型有 gpt-4o-mini、GPT-4o、GPT-4.1，也有不公开的；Mem0 的 LoCoMo 判分提示要求"宽松给分"；LoCoMo 有的去掉第 5 类（对抗题）有的不去；检索预算从 1.6K 到 7K tokens 不等；LongMemEval 在 2025 年 9 月发布过清洗版。一两个点的差距在这些差异面前没有意义。

**LoCoMo**（LLM 判分的准确率，多数只算第 1–4 类）

| 系统 | 分数 | 回答 / 判分模型 | 来源 | 备注 |
|---|---|---|---|---|
| Mem0（论文） | 66.9；图变体 68.4 | gpt-4o-mini / gpt-4o-mini | arXiv 2504.19413 | Zep、LangMem、OpenAI memory 由 Mem0 代跑：66.0、58.1、52.9 |
| Zep（更正后） | 75.1 | 未写明 | getzep/zep-papers | 原先报告约 84%，第 5 类计算有误、已撤回；Mem0 重跑得 58.4，双方有争议 |
| Letta（文件系统智能体） | 74.0 | gpt-4o-mini | Letta 博客（摘要） | |
| Memobase v0.0.37 | 75.8 | Mem0 的评测代码 | memobase 仓库 | |
| MemOS | 75.8（2025-11） | gpt-4o-mini | MemOS 仓库 | 用自己的评测框架报 88.8 |
| MIRIX | 85.4 | gpt-4.1-mini / GPT-4.1 | arXiv 2507.07957（摘要） | |
| Hindsight | 89.6 / 85.7 / 83.2 | Gemini-3 / OSS-120B / OSS-20B | vectorize-io/hindsight-benchmarks | 说明里称有独立复现 |
| Mem0 平台 v3 | 92.5 | 未公开 | mem0ai/memory-benchmarks | 托管平台、检索 top-200，开源版没有这些优化 |
| **CueMem** L1 / L2 / 控制器 | 79.7 / 84.5 / 82.2 | deepseek-flash / qwen3.8-max | [技术报告](report.md) | 后 7 段对话 1,155 题，N9 首次使用；下面 N12 的对比又在其中 200 题上跑过 |

**LongMemEval_S**（500 题；CueMem 是事先划出的 400 题测试集）

| 系统 | 分数 | 回答模型 | 来源 | 备注 |
|---|---|---|---|---|
| 全上下文（原论文） | 60.6 | GPT-4o | arXiv 2410.10813（摘要） | 待对照 PDF |
| Zep | 71.2 / 63.8 | gpt-4o / gpt-4o-mini | arXiv 2501.13956 | 同一篇里全上下文 60.2 / 55.4 |
| Supermemory | 81.6 / 84.6 / 85.2 | gpt-4o / GPT-5 / Gemini-3 | supermemory.ai（摘要） | 另一篇"约 99%"的文章自称是戏仿，不计 |
| Mastra Observational Memory | 84.2 / 94.9 | gpt-4o / gpt-5-mini | mastra.ai（摘要） | |
| Hindsight | 91.4 / 89.0 / 83.6 | Gemini-3 / OSS-120B / OSS-20B | hindsight-benchmarks | |
| Mem0 开源版 | 91.0 | 抽取、回答、判分都用 GPT-5 | mem0ai/memory-benchmarks | 平台版 94.4，模型未公开 |
| MemOS | 77.8（2025-11） | gpt-4o-mini | MemOS 仓库 | 自有评测框架 89.2 |
| **CueMem** L1 / L2 / 控制器 | 90.5 / 93.2 / 90.5 | deepseek-flash | [技术报告](report.md) | 全上下文基线 73.0；会话 ID 泄漏见下文 |

### 同一协议下的对比（N12）

上面的分数不能比。能直接比较的，是我们在同一协议下自己跑的外部系统（D-065）。完整的表格、各题型、成本与配对检验见 [N12 外部基线](results/n12-baselines/README.md)。

- **做法**：每个系统用自己的写入与检索流程，作者公开了评测代码的照着它；抽取模型与向量（经评测网关）、回答提示、回答模型与判分都和 CueMem 相同。
- **数据**：LoCoMo test200r（200 题，分层抽样，不含对抗题），7 段对话（conv-42、43、44、47、48、49、50），4,431 轮、202 个会话。Graphiti、LangMem、Cognee、A-MEM 只跑了 LoCoMo（Mem0 另在 LongMemEval test100r 上跑过：N11 与泄漏对照）。
- **两个协议**：
  - pds（只用 DeepSeek）：所有角色都是 deepseek-flash，判分也是（与回答模型相同，有给自己打分的风险）；向量是本机的 BAAI/bge-small-en-v1.5；没有重排。
  - pq（只用通义）：抽取、回答与外部系统内部的调用都是 qwen3.8-flash，判分 qwen3.8-max（与回答模型同一家族）；向量 qwen3.7-text-embedding，重排 qwen3-rerank。
- 每个配置只跑一次；配对比较用同一批题上的精确符号检验。
- 每个适配层都有偏离上游的地方（Mem0 与 LangMem 放宽了检索条数，pds 下 Graphiti 没有重排、不走 BFS，A-MEM 修了上游的错，共用的向量器只读前 6000 个字符），逐条列表与各适配层的链接见技术报告的 [§13.4](report.md#134-局限)。

| 方法 | pds | pq | 写入的名义成本 pds / pq |
|---|---|---|---|
| 全上下文 | 84.5% | 80.0% | — |
| 朴素检索（dense top-10） | 59.5% | 64.0% | $0 / $0.006 |
| **CueMem L1** | 82.5% | 81.5% | $0.529 / $0.238 |
| **CueMem L2** | **87.0%** | **85.0%** | 同上（L1、L2、控制器共用一份写入） |
| CueMem 控制器 | 83.5% | 83.5% | 同上 |
| Mem0 2.2.1（开源版） | 81.0% | 77.5% | $1.381 / $0.712 |
| LangMem 0.0.30 | 78.0% | 30.0% | $0.563 / $0.225 |
| Cognee 1.6.4 | 77.5% | 74.0% | $2.845 / $1.466 |
| Graphiti（graphiti-core 0.30.2，Kuzu） | 59.0% | 41.5% | $9.992 / $4.515 |
| A-MEM（agiresearch/A-mem@ceffb86，k = 10） | 58.0% | 59.5% | $17.567 / $3.136 |
| A-MEM，k = 40（敏感性，复用同一份写入） | 75.0% | 65.0% | 同上 |

写入成本是 7 段对话的合计，按标价、不计缓存（D-010），比较用这一列。实际花费（扣除缓存命中与折扣，随运行时间和此前试跑留下的缓存而变，只用于记账、不用于比较）pds / pq：CueMem $0.222 / $0.151，Mem0 $0.242 / $0.317，LangMem $0.239 / $0.064，Cognee $0.797 / $1.154，Graphiti $1.508 / $3.908，A-MEM $7.877 / $2.878。

- **CueMem L2 在两个协议下都高于五个外部系统，原始 p 都小于 0.05；每个协议里 L1、L2 对五个系统的 10 个检验一起做 Holm 校正后（D-069），只有 pds 下对 Mem0 不再显著**：
  - pds：对 Mem0 +17 / −5（名义 p = 0.017，校正后 0.068），LangMem +25 / −7（p = 0.002），Cognee +27 / −8（p = 0.002），Graphiti +62 / −6（p < 0.001），A-MEM +64 / −6（p < 0.001）；
  - pq：对 Mem0 +24 / −9（p = 0.014，校正后 0.041），Cognee +30 / −8（p < 0.001），LangMem、Graphiti 与 A-MEM 都是 p < 0.001；
  - 对 k = 40 的 A-MEM 也显著（pds +32 / −8，p < 0.001）；
  - 比全上下文高，但不显著（pds +12 / −7，p = 0.36；pq +19 / −9，p = 0.087）。
- **检索时不调用 LLM 的 L1，在 pds 下与 Mem0、LangMem、Cognee 没有显著差别**：对 Mem0 +14 / −11（p = 0.69），LangMem +24 / −15（p = 0.20），Cognee +20 / −10（p = 0.10）；对 Graphiti +55 / −8、A-MEM +56 / −7（p < 0.001），对 k = 40 的 A-MEM +27 / −12（p = 0.024；只是名义显著，"全文"一族里校正后 0.19）。pq 下显著高于 Cognee（+25 / −10，p = 0.017，校正后 0.041）与 A-MEM（p < 0.001），与 Mem0 没有显著差别（+19 / −11，p = 0.20）。这些检验都以每个系统的一次写入为条件。
- **A-MEM 对检索条数很敏感**：论文的主要设置 k = 10 时与朴素检索相当；作者给 GPT-4o 级模型的 k = 40 在 pds 下高出 17 个点（对 k = 10 +40 / −6，p < 0.001），但每题输入 29,550 tokens，是 L2 的 2.4 倍。
- **换模型的影响**：CueMem、Mem0、Cognee、A-MEM（k = 10）从 pds 换到 pq 只差 0–3.5 个点，Graphiti 与 LangMem 大幅掉分。
  - Graphiti：用它自己的提示词，qwen3.8-flash 抽出的实体少得多（7 段对话 1,253 → 462 个，事实 3,426 → 1,774 条）；pq 下每段对话记下 118–270 条 "Target entity not found" 警告，这些事实被丢掉。pq 下的发言召回 0.545（朴素检索 0.845，CueMem L1 0.95）。
  - LangMem：qwen3.8-flash 用 PatchDoc 把新信息并进少数几条长记忆（705 → 123 条），丢了写入的会话 2 / 202 → 23 / 202。
  - 下降主要在写入一侧（qwen3.8-flash 用它们自己的提示抽出 462 个实体而不是 1,253 个，LangMem 202 个会话里有 23 个没写进去）；共用评测框架在读的一侧的影响（Graphiti 的 0.6 阈值没有按通义向量重调，LangMem 的长记忆在向量器 6000 个字符的输入处被截断）没有单独量过。
  - 这两家的提示词与阈值都没有为通义重调。反过来，CueMem 的抽取提示与阈值是在 qwen3.8-flash 和通义向量上调出来的（N3–N7），pq 对它是主场；pds 下没有哪个系统的抽取提示是对着 deepseek-flash 调的，但 deepseek-flash 是 CueMem 在 N2–N9 的回答模型（共用的回答提示与控制器的各档准确率表都是用它定的），所以两个协议都不完全中立；pds 下 L2 同样领先（对 Mem0 只是名义显著）。

N11 在原协议下（抽取与向量用通义、回答 deepseek-flash、判分 qwen3.8-max）对比过开源 Mem0 2.2（D-055）：LoCoMo 200 题 80.5% 对 CueMem L1 81.0%（持平），LongMemEval 100 题 83.0% 对 92.0%（名义 p = 0.049，多重比较校正后 0.147），Mem0 的写入成本是 2.3–2.9 倍，丢分在时间推理、知识更新与助手说过的细节。N2–N11 发布的 LongMemEval 上检索类方法的数字（包括这一组和上面 LongMemEval 表里 CueMem 的 L1 / L2 / 控制器；全上下文不受影响）都带着会话 ID 泄漏，已修复并做了对照（D-067，[泄漏对照](results/n12-leak/README.md)）：test100r 的消融里 L1、L2 与控制器没有可测的虚高，但 95% 区间仍容许单个方法虚高约 8 个点（L1 +2.0，区间 −3.7 到 +8.1）、L1、L2 与控制器平均约 3–4 个点，这 100 题里只有 5 道拒答题，`_abs` 那部分泄漏几乎测不到；修复后同样设置下 L1 90% 对 Mem0 79%，Mem0 发布的 83% 可能高了几个点。

这里测的 mem0ai 2.2.1 就是只增不改的 v3 算法：PyPI 上的包版本号是 2.x，源码里的抽取提示写的是 "V3 Additive Extraction Prompt (ADD-only with memory linking)"，`add` 不再让 LLM 决定 UPDATE / DELETE。

## 5. N12 借鉴了什么

| 补上的能力 | 照着谁 | CueMem 的做法与不同 | 位置 | 决策 |
|---|---|---|---|---|
| 配置随包发布、数据目录、`pip install` 后能用 | 各家的 Python 包 | 源码仓库里行为不变；安装后数据在 `~/.cuemem`（`CUEMEM_HOME`） | `config.py` | D-060 |
| 换模型供应商：OpenAI、Ollama（本地）、任意 OpenAI 兼容接口 | Mem0、Graphiti、Cognee 的"自带模型" | 预设叠加在默认配置上；向量走 OpenAI 兼容的 `/embeddings`；推理模型的参数差异在模型目录里声明；默认配置的请求逐字不变 | `configs/presets/`、`embed/openai_compat.py` | D-060 |
| Python SDK：`add / search / get_all / get / history / delete / delete_all`，`AsyncMemory`，`from_config` | Mem0 | 同样的方法名与 `{"results": [...]}`；兼容 v3 的 `filters=`、`top_k=`；`add(wait=True)` 返回 ADD / UPDATE 事件，旧版本留在版本链里；`search` 先过控制器 | `sdk.py` | D-061 |
| 改 base_url 就有记忆 | Mem0 的 proxy、Supermemory 的 Memory Router、Memobase 的 OpenAI 补丁 | 每轮先过控制器（L0 不注入检索结果）；证据块放在最后一句用户消息前面、系统提示不动（前缀缓存照常命中）；流式；决定写在响应头里 | `api/proxy.py` | D-062 |
| 导出 / 导入 | Letta 的 Agent File、Cognee 的 COGX、MemOS 的 dump / load | 只搬原始日志与原图，派生记忆在目标机器上重建；遗忘留下的序号空缺照原样保留 | `portable.py` | D-063 |
| 遗忘的预演 | Supermemory、Redis Agent Memory Server 的 `dry_run` | 预演同样沿引用扩散、找没有引用的转述，什么都不删 | `memory.py` | D-063 |
| 按场景调整抽取 | Mem0 的 `custom_instructions`、Graphiti 的 `custom_extraction_instructions` | 追加在抽取提示最后；改了会重建派生记忆（巩固指纹变了） | `write/extract.py` | D-064 |
| 容器镜像与 compose | Mem0、Graphiti、Cognee 的 Docker 部署 | 一个进程同时提供界面、HTTP 接口与记忆代理；compose 带 Qdrant 服务端 | `Dockerfile`、`docker-compose.yml` | D-060 |

N12 之后的第二轮体检补上了 Mem0 兼容的其余部分与多租户（D-069）：

| 补上的能力 | 照着谁 | CueMem 的做法与不同 | 位置 | 决策 |
|---|---|---|---|---|
| `metadata`、过期时间与 filters 的运算 | Mem0 的 `metadata`、`expiration_date` 与 v3 的 filters | 存在原始层（新表 `turn_meta`），不进抽取提示与会话的内容指纹，请求与缓存键不变；事实与片段带上出处的 metadata 与最晚的过期时间；过期只在 SDK 读取时排除，不改写派生记忆 | `sdk.py`、`store/sqlite.py` | D-069 |
| `update()` 与 `reset()` | Mem0 | Mem0 的 `update()` 就地改写；CueMem 在日志里记一句 "Correction: …"，对账按 `edit_of` 取代原来那条（不问 LLM），经得起重建与遗忘；`reset()` 删除数据目录里的每个空间 | `sdk.py`、`write/reconcile.py` | D-069 |
| HTTP 记忆接口与远程客户端 | Mem0 的 REST 接口与 `MemoryClient` | `cuemem serve` 的 `/api/v1` 与 SDK 一一对应，出错是 `{"error": {code, type, message}}`；`MemoryClient` 的签名与 `Memory` 逐一相同、抛出同样的异常，代码在本地与共用的服务之间只换一行 | `api/memories.py`、`client.py` | D-069 |
| 按用户鉴权 | Mem0 的空间划分（user_id、agent_id） | 限定作用域的令牌：每个令牌列出能访问的用户与 Agent；点名作用域之外的空间回 403，按 ID 找的记忆在作用域之外时与不存在的一样（404）；`/api`、`/api/v1`、界面与记忆代理都检查（第三轮之后还有 `/mcp`） | `api/auth.py` | D-069 |
| 记忆代理的覆盖面 | OpenAI 的 Embeddings 与 Responses API | `/v1/embeddings`；`/v1/responses` 的一个子集（文字与图片输入、`reasoning.effort`、`text.verbosity`、JSON 的输出格式，D-076 起有文字的流式），其余回 501（工具、存下的响应）；每个响应写明实际转发的模型（`X-CueMem-Model`），不认识的模型可以拒绝（`unknown_model: reject`） | `api/proxy.py` | D-069、D-076 |

第三轮体检补上了用过这些项目的人最先会碰到的缺口（D-070）：

| 补上的能力 | 照着谁 | CueMem 的做法与不同 | 位置 | 决策 |
|---|---|---|---|---|
| Mem0 的写法与配置报错 | Mem0 2.x | `update(memory_id, text=...)`（`data=` 留作别名）、`show_expired`、`limit` / `top_k` 要是正数、`MemoryClient(host=...)`。Mem0 格式的配置字典报 ValueError 并给出改写提示，不再悄悄忽略；分数只用来排序，所以没有 `threshold` | `sdk.py`、`config.py`、`client.py` | D-070 |
| 每个 ID 都能按 ID 用 | Mem0 对 `search` 给出的任何 ID 都能 `get` / `delete` | `search` 给出的对话片段与图片的 ID 也能 `get`、`delete`；`media(id)` 与 `GET /api/v1/media/{id}` 返回图片原文件。删除遗忘的是整轮对话 | `sdk.py`、`api/memories.py` | D-070 |
| 抽取状态的查询 | — | `status()`：待抽取与抽取失败的会话、出错与重试时间，`/api/v1/status` 也有；后台失败记警告日志 | `sdk.py`、`write/consolidate.py` | D-070 |
| 令牌之后的 HTTP 上的 MCP | Mem0 与 Graphiti 的托管 MCP | `cuemem serve` 的 `/mcp`（Streamable HTTP），令牌与作用域同 `/api`；`X-CueMem-User` 选空间 | `api/mcp.py` | D-070 |
| 带类型的约定 | Mem0 与 Supermemory 的 TypeScript SDK | `/api/v1` 带类型的 OpenAPI 快照（`docs/openapi-v1.json`），可以生成 TypeScript 的类型；`py.typed` 与带类型的异步类。没有手写的 TypeScript 包 | `api/memories.py`、`_async.py` | D-070 |

第六轮体检又补上三项（D-073）：

| 补上的能力 | 照着谁 | CueMem 的做法与不同 | 位置 | 决策 |
|---|---|---|---|---|
| 直接放进提示词的上下文 | Zep 的 `thread.get_context`、Memobase 的 `context()` | `Memory.context(query)` 与 `POST /api/v1/context` 返回记忆代理注入的那段证据块（带日期与有效状态的事实、按时间排列的对话片段、画像，`</memory>` 已转义）以及块里编号对应的 ID，不调用模型；档位仍由控制器选，缺省把 L0 抬到 L1 | `sdk.py`、`evidence.py`、`api/memories.py` | D-073 |
| 幂等的写入 | HTTP 接口常用的幂等键 | `add(idempotency_key=)` 与 `Idempotency-Key` 头让 24 小时内重发的 add 只写一次；发言遗忘之后再重发返回 `forgotten`，不再写回去 | `sdk.py`、`store/sqlite.py` | D-073 |
| 不用重启的令牌管理 | — | `cuemem keys add\|list\|revoke` 生成、列出与吊销限定作用域的令牌（只存 sha256）；运行中的服务约一秒内重新读入令牌文件，读入出错时从不关掉鉴权 | `cli.py`、`api/auth.py` | D-073 |

第七轮体检又补上两项（D-074）：

| 补上的能力 | 照着谁 | CueMem 的做法与不同 | 位置 | 决策 |
|---|---|---|---|---|
| 批量删除 | Mem0 的 `MemoryClient.batch_delete` | 四个类都有 `delete_many(ids, dry_run=False)` 与 Mem0 写法的 `batch_delete(memories=[{"memory_id": ...}])`，HTTP 是 `POST /api/v1/memories/batch-delete`：最多 100 个事实、对话片段或图片的 ID，先全部认出，每个用户遗忘一次、重建一次；不认识的 ID 列在 `missing` 里。`delete_all(run_id=..., dry_run=True)` 预演遗忘一段 run | `sdk.py`、`api/memories.py` | D-074 |
| 删掉过期的记忆 | Mem0 的 `expiration_date` | `CUEMEM_EXPIRED_RETENTION_DAYS`（缺省不设）让 `cuemem serve` 与 `cuemem proxy`（D-077 起还有 `cuemem mcp`）在过期 N 天之后遗忘这些发言，连同由它们派生的一切，启动时与之后每天一次；`cuemem forget --expired` 手动做。在那之前过期的记忆只是不给出 | `memory.py`、`api/app.py`、`cli.py` | D-074 |

第八轮体检又补上一项（D-075）：

| 补上的能力 | 照着谁 | CueMem 的做法与不同 | 位置 | 决策 |
|---|---|---|---|---|
| 导入 Mem0 的导出 | Cognee 从 Mem0 / Zep / Letta 的导入 | `cuemem import FILE --from mem0`、`load(data, format="mem0")` 与带 `"format": "mem0"` 的 `POST /api/v1/import` 读 Mem0 `get_all` 的结果：一条记忆一个会话，ID 由 Mem0 的 ID 与更新时间算出，每个空间一个事务，所以重复导入什么都不加，改过的记忆取代旧的事实。事实由 CueMem 重新抽取（每条记忆一次调用）；Mem0 的历史版本不导入 | `portable.py`、`cli.py`、`sdk.py`、`api/memories.py` | D-075 |

第九轮体检（D-076）没有加新的接口，把已有的补宽了：经记忆代理的工具调用后续请求带着这一轮的记忆，转发的补全记进用量账本（`cuemem usage` 的 `proxy` 角色）；`/v1/responses` 收图片、`reasoning.effort`、`text.verbosity` 与 JSON 的输出格式，文字可以流式；`/mcp` 报出版本号、工具的标题与只读、破坏性的提示；`MemoryClient` 可以自己重试（`max_retries`，`add` 带生成的幂等键）；导出是开始那一刻的空间；导入时按最多 256 句发言一批向量化；抽取的回复在供应商的输出上限处被截断时对半分开再抽，不再一直失败。

第十轮体检又补上五项（D-077）：

| 补上的能力 | 照着谁 | CueMem 的做法与不同 | 位置 | 决策 |
|---|---|---|---|---|
| 导入聊天记录 | ChatGPT 与 Claude 的数据导出 | `cuemem import --from chatgpt\|claude` 读导出的 zip、解压出的目录或 `conversations.json`：一个对话一个会话（ID 由对话的 ID 算出），只要用户与助手说的文字（图片、附件、工具调用与思考过程只计数、不导入），重复导入只加新的发言，改写过的对话报告出来。`--url` 经正在运行的服务导入，`--batch` 让大的导入可以续传。两家都没有公布导出的格式，测试只用了合成的样例 | `portable.py`、`cli.py` | D-077 |
| 编码助手的钩子 | Claude Code 的钩子 | `cuemem hook profile \| recall \| capture`：每句话由控制器想起一次，输出带引用说明的 `<memory>` 块，不超过 Claude Code 的 10,000 个字符（`context(max_chars=)`，排除当前会话），用户的话与最后的回答写进一个 run，任何出错都是退出码 0、标准输出为空 | `hooks.py`、`cli.py`、`examples/claude-code-hooks.json` | D-077 |
| 运行指标 | Prometheus 的文本格式 | 要显式打开的 `GET /metrics`，只给管理令牌：请求数、耗时、按原因分的拒绝次数、会话、写回、抽取任务与 LLM 调用，标签的取值出自封闭的集合（没有用户、空间、令牌名与路径），没有新的依赖 | `api/metrics.py` | D-077 |
| 按令牌的每日预算 | — | 限定作用域的令牌上的 `max_daily_tokens`：记忆代理替这个令牌转发的 token 按天累计，超出预算的请求得到 429 `budget_exceeded`。数的是 token 不是钱，只数经 `/v1/chat/completions` 与 `/v1/responses` 的 | `api/proxy.py`、`llm/ledger.py`、`api/auth.py` | D-077 |
| 记忆用什么语言写 | — | `Memory(language=…)` / `consolidation.language`：`"auto"` 让抽取模型跟用户的语言，或者写一个语言名；缺省的规则（按汉字比例写成中文或英文）与它的请求不变。模型是否照做没有实测 | `write/extract.py`、`config.py`、`sdk.py` | D-077 |

同一轮还把已有的补宽了：用户、Agent 与 run 的 ID 最多 256 个字符；最后一句用户消息之后只有系统消息的请求，记忆代理当作新的一轮；不是 ASCII 的与很长的会话名不再并成一个会话；记忆代理与几个集成的出错事件写进了 trace 文件；`/health` 里看得到留着的写回；带年份的、几个字的数字的、繁体与全角写法的中文时间表达认得了；印度与东南亚文字的名字留着元音符号；另有一页[配置参考](configuration.md)与一节 MCP 客户端的配置文件（[集成](integrations.md#mcp-客户端的配置文件)）。

## 6. 刻意没有照搬的

- **让 LLM 自己决定检索、自己改记忆作为默认**（Letta、LangMem 的工具式记忆）：这正是 CueMem 研究的对照组（B3 ReAct）。N9 的结论是它在文本上强、在图片上弱（MemLens 46.7%），成本也更高（LoCoMo 每千题 $3.15，L1 是 $1.44）。保留为 `mode="agent"` 与 Agent 的 `memory_search` 逃生通道，不作默认。
- **只增不改**（Mem0 v3）：省掉对账的调用，但矛盾的事实会堆积，"现在住哪"要回答模型临场判断。CueMem 的 H4 实验里有效期本身在知识更新题上没有显示出收益（各变体都是 96.5%，见技术报告），但版本链让 `history()`、按时间回放、遗忘后旧事实自动恢复成为可能，这些是产品能力，不只是分数。
- **图数据库、二十几种向量库**：单用户的记忆量级下，嵌入式 SQLite + Qdrant 足够（N11 的延迟基准：服务端模式 4.6 万个检索单元时读路径本机部分 91 ms）；多实例部署要换掉 SQLite 是已知局限（D-056），这比多接几种向量库更要紧。
- **托管平台的功能**（webhook、分类、平台版检索优化）：不在开源项目的范围里。

## 7. 还差什么

按"用户最先会碰到"的顺序：

1. **更多框架集成**：已经有 OpenAI Agents SDK、LangGraph / LangChain 与 Claude 的 memory tool（[框架集成](integrations.md)）；还缺手写的 TypeScript 客户端（别的语言经 HTTP 的 `/api/v1`，它的 OpenAPI 快照可以生成 TypeScript 的类型）与 Vercel AI SDK 中间件、LangGraph 的 `BaseStore`、CrewAI、AutoGen 等。Claude 的 memory tool 没有在真实的 Claude 上跑过。
2. **多租户与多实例**：有了限定作用域的令牌，每个令牌只能访问列出的用户与 Agent（第二轮体检，D-069）。HTTP 上的 MCP（`/mcp`）与限定作用域的令牌自己的 `/api/v1/reset` 是第三轮补上的（D-070），可选的按令牌上限（`rate_per_minute`、`models`、`max_output_tokens`）是第四轮（D-071）。第六轮（D-073）起，`cuemem keys` 生成与吊销令牌，令牌文件改了不用重启，每个令牌同时处理的请求有上限。第七轮（D-074）起，一把锁让一个数据库只由一个进程打开（用 Qdrant 服务端时也一样），每个用户进行中的对话会话、代理会话与 `/api/v1` 的 run 都有上限。第八轮（D-075）起，本地模式在打开文件数的上限之前就不再建新空间（回 503 `capacity`，而不是让所有请求都出错），令牌可以限定自己最多几个空间（`max_spaces`）。第十轮（D-077）起，令牌可以写经记忆代理的每日 token 预算（`max_daily_tokens`），ID 最多 256 个字符。还缺：按钱算的预算，以及把抽取与向量化也算进去的预算；Qdrant 本地模式每个用户空间一直开着一个文件，用户多时要换服务端；多实例部署需要把 SQLite 换成 Postgres。
3. **更多外部基线**：Graphiti、LangMem、Cognee、A-MEM 已在同一协议下跑过（LoCoMo，只用 DeepSeek 与只用通义两个协议，见 §4）。还没跑的：Letta、MemOS、Supermemory 等。Graphiti、LangMem、Cognee、A-MEM 只跑了 LoCoMo（Mem0 另在 LongMemEval test100r 上跑过：N11 与泄漏对照）：它们在 LongMemEval 上写入太贵、太慢（Graphiti 每条消息一个 episode，A-MEM 在通义下每轮约 15 秒）。每个配置只跑了一次。
4. **预设的验证**：OpenAI 与 Ollama 预设只做了离线测试，没有在真实模型上跑评测；巩固的相似度阈值是按通义向量调的，换向量模型后可能要重调。
5. **记忆的过期**：Mem0 的 `metadata`、filters 与 `expiration_date` 已经补上（第二轮体检，D-069）；第五轮体检起（D-072）过期也在 `answer()`、记忆代理、MCP 与 HTTP 的 recall、画像、对话 Agent 与各集成里生效，第七轮（D-074）起浏览的接口与 `cuemem ask` 也不给（`cuemem inspect` 标出来）；在这些召回的地方过期的记忆不再占召回的名额（SDK 的 `search` 仍在检索之后过滤），`CUEMEM_EXPIRED_RETENTION_DAYS` 可以把它们真的删掉。第八轮（D-075）起实体列表不再给出只有过期的事实提到的实体；Supermemory 那样自动认出临时事实、让它过期的还没有。
6. **面向开发者的英文文字**：命令行的提示、核心模块抛出的大部分异常（包括 `/api` 的报错）与 SDK 的大部分文档字符串是中文，这一点有意不改；另写了一份英文的接口参考（[docs/en/api.md](en/api.md)，中文版 [docs/api.md](api.md)，D-069）。SDK 自己的报错、`/api/v1`、记忆代理、MCP 工具与界面是英文（N12 之后的体检，D-068）。
7. **正式发布**：CueMem 还没有发布到 PyPI，从 GitHub 安装（`pip install "cuemem @ git+https://github.com/FlickYan/cuemem"`）；PyPI 上名叫 cuemem 的包不是这个项目（D-071）。第八轮体检起每合入一轮升一次版本号（那一轮是 0.8.0，第九轮之后是 0.9.0，D-076，第十轮之后是 0.10.0，D-077），合并之后由维护者在 GitHub 上打 `vX.Y.Z` 标签（写这段话时远端只有 `v0.8.0`），标签有了之后安装时可以固定在审过的版本上；这一轮的决策记录就是发布说明（D-075）。
