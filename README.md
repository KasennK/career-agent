# AgentSprint

原生 Python Agent 开发练习，面向 Agent 开发实习。Task 01 使用标准库验证 HTTP 底层机制；Task 02 起使用 OpenAI Python SDK，不依赖 LangChain 或 LangGraph。

## 环境

Python 3.13，使用项目独立 `.venv`。第一阶段任务 01 仅依赖 Python 标准库。

```bash
cd "/Users/haku/intership preparation/AgentSprint"
source .venv/bin/activate
python --version
python -m unittest discover -v
```

测试使用模拟 HTTP 响应，不需要真实 API Key，不会产生 API 费用。任务未实现时，测试预期失败。

## 开发路线（一次只做一个任务）

1. LLM API Client：发出请求、解析回复。
2. Tool Calling：描述工具、执行模型选择的工具。
3. Agent Loop：重复执行模型与工具直到结束。
4. Context Management：维护多轮消息历史与上下文。
5. 集成验证、错误处理与项目说明。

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
