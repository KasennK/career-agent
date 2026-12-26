# AgentSprint

原生 Python Agent 开发练习，面向 Agent 开发实习。Task 01 使用标准库验证 HTTP 底层机制；Task 02–03 使用 OpenAI Python SDK 实现原生工具调用与循环；Task 04 起采用 LangChain 与 LangGraph，保留原生实现为学习参考。

## 环境

Python 3.13，使用项目独立 `.venv`。第一阶段任务 01 仅依赖 Python 标准库。

```bash
cd "/Users/haku/intership preparation/AgentSprint"
source .venv/bin/activate
python --version
python -m unittest discover -v
```

测试使用模拟 HTTP 或模型响应，不需要真实 API Key，不会产生 API 费用。任务未实现时，测试预期失败。

## 开发路线（一次只做一个任务）

1. LLM API Client：发出请求、解析回复。
2. Tool Calling：描述工具、执行模型选择的工具。
3. Agent Loop：重复执行模型与工具直到结束。
4. 框架版 Career Agent：使用 LangChain 组件及 LangGraph 运行时。
5. 按求职功能需要扩展状态管理、RAG、持久化和服务接口。

## 任务 01：实现最小 LLM API Client

编辑 `agentsprint/llm.py` 中的 `call_llm`，保留函数签名。

- 输入：消息字典列表，例如 `[{"role": "user", "content": "你好"}]`。
- 输出：模型回复的文本字符串。
- 配置：读取 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` 三个环境变量；缺失或为空时抛出 `ValueError`，且不发请求。
- 请求：向 OpenAI 兼容接口 `${LLM_BASE_URL}/chat/completions` 发送 POST；避免 URL 尾部重复斜杠；请求头包含 Bearer 鉴权与 JSON Content-Type。
- 请求体：JSON，至少包含 `model` 和 `messages`。
- 使用 `urllib.request`，调用 `urlopen` 时通过关键字 `timeout` 设置正数超时。
- 解析 JSON 响应，提取 `choices[0].message.content`。

### 实现提示（非答案）

1. 从环境变量读取并校验配置。
2. 构造 Python 字典，序列化为 JSON，再编码为 UTF-8 字节。
3. 使用 `urllib.request.Request` 创建请求，通过 `urllib.request.urlopen` 发送并读取响应。
4. 将响应 JSON 反序列化为字典，返回文本。

### 验收

`python -m unittest discover -v` 中两项测试均通过，再在本地配置真实 API 进行一次人工调用。不要提交私密配置或密钥。

实际调用前，复制 `.env.example` 为 `.env`，填写真实信息，然后在当前终端加载：

```bash
set -a
source .env
set +a
```

Python 标准库不会自动加载 `.env` 文件。不要把密钥发到聊天中。

## 任务 02：最小 Tool Calling（使用 SDK）

保留 Task 01 的 `call_llm`（纯文本接口），Tool Calling 使用 OpenAI Python SDK 的 Chat Completions 接口接收完整 assistant message。真实 API 所选模型必须支持该接口的工具调用。

### 分步任务

1. 在 `agentsprint/tools.py` 的 `TOOLS` 中填写 `add(a: int, b: int)` 的工具描述：名称、用途、JSON Schema 参数类型及必填字段。
2. 使用 SDK 将消息与工具描述交给模型，检查返回的 `tool_calls`。
3. 解析 JSON 参数，校验工具身份与参数，再执行本地函数。
4. 保留 assistant 工具调用消息，并将带 `tool_call_id` 的工具结果回传给模型获取最终回复。只做固定的一轮，不在本任务实现 Agent Loop。

SDK 安装（本地终端，项目虚拟环境）：

```bash
python -m pip install -r requirements.txt
```

当前第一步可用标准库测试，无需 SDK 或 API Key：

```bash
python -m unittest tests.test_tools -v
```

## 任务 03：Career Agent 最小 Agent Loop

目标：复用 SDK 请求与本地工具执行函数，允许模型根据上一轮工具结果发起下一轮工具调用，直到生成最终回复或达到轮数上限。

- `agentsprint/career_tools.py`：演示岗位要求查询及技能差距比较（固定演示数据，不是真实招聘信息）。
- `agentsprint/agent_loop.py`：待实现 `run_agent(client, model, messages, max_rounds=5)`，每轮调用模型；无工具调用时保存并返回最终助手回复，否则执行并追加结果。最后一次允许的模型请求若仍要求工具，抛出 `RuntimeError`，不执行无法回传的工具调用。
- `python -m unittest tests.test_agent_loop -v`：验证直接回答、连续两次求职工具调用、轮数上限。模拟测试不产生 API 费用。

原生循环验收后，将尽快转向 LangChain / LangGraph，使后续任务直接服务 Career Agent 功能。

## 任务 04：框架版 Career Agent

采用 LangChain v1 `create_agent`（内部使用 LangGraph），不再重复实现原生循环。仅在需要自定义流程时引入 `StateGraph`。保留原来的 `career_tools.py`、`agent_loop.py` 等文件。

- 安装：`python -m pip install -r requirements.txt`，继续使用项目 `.venv`。模型适配器为 `ChatDeepSeek`，复用原有 `LLM_MODEL`、`LLM_API_KEY`、`LLM_BASE_URL`。
- 当前练习：填写 `agentsprint/framework_agent.py` 的 `build_career_agent(model)`；输入为模型组件，输出为已编译、可 `invoke` 的 Agent。复用两项现有求职函数作为工具，通过系统提示词说明其职责及演示数据限制。无需重复编写 JSON Schema 或工具循环。
- 模拟验收：`python -m unittest tests.test_framework_agent -v`。随后执行全量测试。
- 真实演示（需加载 `.env`，会实际请求模型）：`python -m labs.demo_framework_agent`。框架执行步数由 `recursion_limit` 限制，不等同于原生模型请求轮数。
- 官方资料：[Agents](https://docs.langchain.com/oss/python/langchain/agents)、[LangGraph v1](https://docs.langchain.com/oss/python/releases/langgraph-v1)、[ChatDeepSeek](https://docs.langchain.com/oss/python/integrations/chat/deepseek)。

## 任务 05：RAG 知识库

目标：让 Career Agent 检索知识库并根据来源回答。按文档加载、分块、Embedding、向量索引与检索、Agent Tool 接入顺序逐步开发。首版使用公开可提交的虚构演示资料，不将私人简历或真实密钥加入仓库。

### 05.1 文档加载

- 样例：`data/demo_knowledge/agent_intern.md`（虚构岗位练习资料）。
- 实现 `agentsprint/knowledge.py` 的 `load_documents(path)`，支持字符串路径和 `Path` 对象，读取 UTF-8 文本，返回一个 `Document` 对象组成的列表。`page_content` 保留正文，`metadata["source"]` 保存文件名；缺失文件抛出 `FileNotFoundError`。
- 使用 `pathlib` 和 LangChain 的 `Document`，无需引入不再维护的 `langchain-community` 仅为读取 Markdown。后续按实际格式扩展文档加载器。
- 验收：`python -m unittest tests.test_knowledge -v`；全量测试：`python -m unittest discover -v`。此步骤不调用任何 API。

### 05.2 文本分块

- 实现 `agentsprint/knowledge.py` 中的 `split_documents(documents, chunk_size=200, chunk_overlap=30)`。
- 使用 `langchain_text_splitters.RecursiveCharacterTextSplitter` 的 `split_documents` 方法，输入和输出均为 `list[Document]`，保留来源元数据。默认按照字符数计量，不是 token 数；重叠长度并非对每对相邻分块都严格保证。
- 验收：`python -m unittest tests.test_knowledge -v`，检查大小参数、长文本重叠、来源保存及空列表处理。

### 05.3 Embedding

- 使用 `GoogleGenerativeAIEmbeddings`，将真实 Gemini API Key 配置在本地 `.env` 的 `GOOGLE_API_KEY`，并配置 `EMBEDDING_MODEL=models/gemini-embedding-001`。保留 DeepSeek 聊天模型的原配置。
- 实现 `agentsprint/knowledge.py` 的 `build_embeddings()`，从环境变量读取这两个配置并创建模型组件；构造模型本身不发送文本。
- `python -m unittest tests.test_knowledge -v` 测试配置，无网络调用；`python -m labs.demo_embeddings` 实际使用 Gemini API 向量化虚构演示资料与查询（需加载环境变量，可能产生费用）。
- 后续向量存储复用同一 Embedding 模型，无需手动重复向量化。

### 05.4 向量存储与语义检索

- 实现 `build_vector_store(chunks, embeddings)`，创建 `InMemoryVectorStore`，使用 `add_documents` 添加文档块，再返回向量库。框架自动调用 Embedding 模型并保存正文、向量和 metadata。
- 使用 `store.similarity_search(query, k=...)` 检索，框架自动向量化查询并基于余弦相似度排序。首版仅内存存储，关闭程序后丢失索引，不代表持久化数据库。
- `python -m unittest tests.test_knowledge -v` 使用固定二维测试向量进行实际向量库检索，不需要 API Key，也不衡量真实语义效果。
- `python -m labs.demo_retrieval` 使用真实 Gemini API 建索引并检索虚构演示资料（加载 `.env` 后运行，可能产生费用）。

### 05.5 Agentic RAG：检索工具接入

- 实现 `build_retrieval_tool(store)`：使用 `store.as_retriever(search_kwargs={"k": 2})` 转换为 Retriever，再用 `create_retriever_tool` 创建工具 `search_knowledge`，通过已有 `document_prompt` 保留正文及来源。
- `build_career_agent(model, retrieval_tool=...)` 可选接入检索工具，不传则保持原有 Agent 用法。索引在 Agent 启动时构建一次；工具只接收查询文本，不接受模型生成的路径、向量库对象或凭据。
- `python -m unittest discover -v` 验证工具结果、来源及模拟 Agent 工具调用，不测试真实模型选择或回答质量。
- `python -m labs.demo_agentic_rag` 在加载 `.env` 后运行真实 DeepSeek + Gemini API；使用虚构岗位练习资料，可能产生费用。

## 任务 06：证据驱动的岗位匹配与能力分析

目标：分析真实 JD 和经用户确认的候选人资料，复用 Task 05 的检索工具，使用结构化输出逐条记录岗位要求、候选人证据及未确认能力。不因简历未写某项能力而认定候选人不具备该能力，不编造分数或经历。

### 06.1 Pydantic 数据模型

- 在 `agentsprint/matching.py` 实现 `RequirementMatch(BaseModel)` 的字段：`requirement: str`、`jd_quote: str`、`status: Literal["supported", "partial", "unverified"]`、`candidate_quotes: list[str]`。全部必填，禁止额外字段；无证据时允许空列表。
- `supported` 表示资料支持该要求（不是独立验证能力），`partial` 表示部分支持，`unverified` 表示无法确认。原文引用及跨字段证据规则在后续步骤进行验证，Pydantic 此步仅校验结构。
- 验收：`python -m unittest tests.test_matching -v`，不需要模型 API。测试数据为人工构造样例，并不代表真实候选人经历。
- 后续：证据校验 → Structured Output（`create_agent` 的 `response_format`）→ 复用检索与真实 JD/候选人资料验收。私人资料不提交 Git；真实资料发送外部模型前须明确范围并脱敏。

### 06.2a 匹配状态与证据一致性

- 实现 `RequirementMatch.check_evidence(self)`，通过 Pydantic v2 `@model_validator(mode="after")` 验证已通过类型校验的整个对象。
- `supported` 与 `partial` 必须至少有一条候选人证据；任何证据引用都不能是空字符串或纯空白；`unverified` 可以没有证据。违反时抛出 `ValueError`，通过时返回 `self`。
- 此步只保证字段之间的一致性，不证明引文存在或足以支持结论；下一步校验原文。
- 验收：`python -m unittest tests.test_matching -v`。

### 06.2b 原文证据核对

- 实现 `verify_evidence(match, jd_text, candidate_text)`：核对 `jd_quote` 非空且为 JD 原文的连续子串，核对每一条 `candidate_quotes` 非空且出现在候选人原文，而非 JD（首版使用严格的大小写及字符匹配）。引用不通过时抛出 `ValueError`，通过时正常返回 `None`。
- 不需要证据的 `unverified` 仍须提供真实 JD 引文。此校验只能验证引用存在，不能单独证明引用支持结论或候选人自述属实。
- 验收：`python -m unittest tests.test_matching -v`，使用固定合成资料，不向任何外部服务发送个人数据。


### 06.3 Structured Output

- `MatchReport` 封装非空的 `list[RequirementMatch]`；通过 LangChain `ToolStrategy` 指定结构化响应，返回的 Pydantic 对象位于 Agent 最终状态的 `structured_response` 字段。
- 练习：实现 `agentsprint/framework_agent.py` 的 `build_matching_agent(model, retrieval_tool)`，仅注册传入的检索工具，不使用虚构岗位工具。调用者须传入候选人资料专用的检索工具。
- 验收：`python -m unittest tests.test_framework_agent -v`，使用合成资料和预设模型响应，不调用真实 API。
- 结构化输出不保证内容真实；下一步将原文证据校验接入运行流程，并在确认数据范围后使用真实资料验证。
- 官方资料：[Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)。


### 06.4a Agent 运行与证据核对

- 实现 `run_matching_agent(agent, jd_text, candidate_text)`：传入已构建的岗位匹配 Agent、JD 原文与候选人原文。通过 `agent.invoke` 发送 JD（`recursion_limit=15`），取出 `structured_response`，对 `report.matches` 的每一项执行 `verify_evidence`，全部通过后返回报告。
- 候选人原文仅在本地进行逐字核对；检索仍由 Agent Tool 完成，调用者须保证检索语料与候选人原文一致。任何引用检查失败均抛出异常，不返回未校验报告。
- 验收：`python -m unittest tests.test_framework_agent.MatchingWorkflowTests -v`。此步测试使用模拟 Agent 响应，不产生 API 请求；原文存在不等于语义支持或候选人能力属实。

### 06.4b 真实资料验收入口

- 将脱敏后的真实 JD 与候选人资料分别保存至 `data/private/jd.md` 和 `data/private/candidate.md`，该目录已加入 .gitignore。
- `python -m labs.demo_matching` 只读取本地文件并检查非空，不请求 API。
- 确认资料发送范围并加载本地环境变量后，`python -m labs.demo_matching --send-to-api` 才会调用 Gemini Embedding（候选人分块、检索查询）及 DeepSeek（JD、检索结果等交互内容），可能产生费用。可用 `--jd`、`--candidate` 指定路径。
- 程序仅在原文校验通过后打印报告；引文存在不代表能力属实，真实匹配准确率尚待人工核对。请勿将私人报告、密钥或未经脱敏的资料提交至 Git。
