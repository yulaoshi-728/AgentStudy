# AgentStudy

因为要找实习所以开始学习老牧师AGENT了。

> 学习笔记：[docs/学习笔记.md](docs/学习笔记.md)  
> 当前进度：约 50%（按原 30 天计划的内容覆盖度）。

## 30 天 Agent 开发 · 阶段 1：工具调用、记忆、RAG 与小评测

目标：先跑通 **LLM API → 工具调用 → 多轮记忆 → 文档切块** 这四个最小积木。这是后面做完整 RAG、FastAPI 和部署的基础。

## 当前进度

- [x] 项目骨架
- [x] 虚拟环境 `.venv`（Python 3.12）
- [x] 依赖：`openai`、`python-dotenv`、`pytest`
- [x] 填入自己的 API Key
- [x] 跑通 `check_llm`
- [x] 手写 function calling 循环（时间 + 计算器两个工具、参数校验、单元测试）
- [x] 多轮对话记忆（`AgentSession`，`/reset` 清空）
- [x] RAG 第一块：读取文档并切块
- [x] 关键词检索（jieba 分词 + 简单打分）
- [x] embedding 向量检索（本地 `BAAI/bge-small-zh-v1.5`）
- [x] RAG 接入 Agent（`search_library_rules` 工具 + 来源标注）
- [x] 小评测：整篇文档 vs RAG（6 个可回答 + 1 个不可回答）

## 你只需要做三件事

### 1. 准备一个 API Key

默认用 DeepSeek（OpenAI 兼容接口）：

1. 打开 <https://platform.deepseek.com/>
2. 登录后在「API keys」里创建一个 Key
3. 按量计费，先充少量即可

已经有通义千问、MiniMax、OpenAI 或其他 OpenAI 兼容平台的 Key，也可以直接用，只改 `.env` 里的 `LLM_BASE_URL` 和 `LLM_MODEL`。

> **不要把 Key 发到聊天里，也不要提交到 Git。** `.env` 已经被 `.gitignore` 忽略。

### 2. 编辑 `.env`

> 注意：要编辑的是**本地项目根目录**里的 `.env`，不是 GitHub 仓库里的文件。`.env` 已被 `.gitignore` 忽略，不会被提交到 GitHub。

项目根目录的 `.env` 已经由 `.env.example` 复制好了。打开它，把：

```dotenv
LLM_API_KEY=your_api_key_here
```

换成你自己的 Key。`.env` 目前长这样：

```dotenv
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
LLM_TEMPERATURE=0
```

如果你用通义千问 / DashScope，改成：

```dotenv
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus
```

### 3. 运行检查脚本

在项目目录打开 PowerShell：

```powershell
cd C:\Users\1\Documents\deepseek-harness\default-workspace\agent-learning
.\.venv\Scripts\python.exe -m agent_learning.scripts.check_llm
```

预期输出类似：

```text
Python: 3.12.14
API: https://api.deepseek.com | 模型: deepseek-chat（Key 已读取，不显示）
正在调用模型，请稍等……
回复：环境已连通
耗时：1.23s | 模型：deepseek-chat
tokens：prompt=..., completion=..., total=...
成功：API 连通。第一步完成。
```

看到 **“成功：API 连通。第一步完成。”** 就表示第一步完成了。

## 第 2 步：第一个小 Agent（时间 + 计算器）

这一版没有用任何 Agent 框架。核心循环只有三步：

1. 把 `messages` 和 `tools` 发给模型；
2. 模型返回 `tool_calls` → 校验参数、执行本地函数 → 把结果以 `role="tool"` 加回 `messages`；
3. 再发给模型，直到它不再调用工具，输出最终回答。

为了让你先看懂循环，这里只放两个一眼能懂的工具：

| 工具 | 作用 |
|---|---|
| `get_current_time` | 返回当前日期、时间、星期（读系统时间） |
| `calculate` | 计算数学表达式，例如 `23 * 17`、`1 + 2 * 3` |

之前“班级”那套模拟数据已经移除，现在的工具不依赖任何业务数据。

运行（默认问题）：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.tool_loop
```

也可以传入自己的问题：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.tool_loop "今天星期几？"
```

预期能看到模型分步调用工具，类似这样：

```text
用户：现在几点？顺便帮我算一下 23 * 17 等于多少？

[第 1 步] 模型决定调用 2 个工具
  调用：get_current_time({})
  调用：calculate({"expression": "23 * 17"})

助手：现在是 2026年12月20日 星期日 21:18:49（中国标准时间）。23 × 17 = 391。
```

跑单元测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 第 3 步：多轮对话记忆（已完成）

模型本身没有记忆。它每次只能看到本次请求里的 `messages`。所以“记忆”的实现很简单：**不要清空 messages，下一轮继续把它一起发给模型。**

现在用 `AgentSession` 保存一个会话；`/reset` 会清空历史。

运行：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.chat
```

> 记忆只在**当前这个 `chat` 进程**里有效。退出程序、重新运行命令、执行 `/reset` 都会清空记忆。

可以这样聊：

```text
你：我叫小明，正在学 Java。
助手：好的，小明……

你：我叫什么名字？
助手：你叫小明……

你：/reset
记忆已清空，重新开始。
```

命令：

- `/history`：查看当前会话保存了哪些 messages
- `/reset`：清空对话记忆
- `/exit`：退出

注意：对话越长，`messages` 越大，token 和成本也越高。真实项目需要做上下文裁剪或摘要；后面会讲。

## 第 4 步：RAG 第一块——读文档、切块（已完成）

RAG 的作用：模型不认识你的私有文档。做法是先从文档里找出和问题最相关的一小段，把这一小段放进 prompt，再让模型回答。

这一步只做“切块”，还没做检索，也没接向量库。

示例文档：`data/library_rules.md`。

运行：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.chunk_demo
```

输出示例：

```text
文档：...\data\library_rules.md
总字符数：315
切成 2 块（chunk_size=180, overlap=30）

--- 第 1 块（153 字）---
# 星河图书馆借阅规则
...

--- 第 2 块（159 字）---
## 逾期与赔偿
...
```

这里的切法是：先按 Markdown 标题分节，再按长度切长节，最后把短节合并。这样能尽量避免把“标题”和“它下面的正文”分到两个块里。

注意：切块是**确定性的代码**，不是模型决定的。标题级别不参与优先级判断；程序只是按文档顺序把每一节往当前块里装，装不下就开新块。边界由 `chunk_size` 和各节长度决定。

关键参数：

- `chunk_size`：每块最多多少字符；太大检索不精准，太小容易丢上下文。
- `overlap`：切长节时相邻块重叠多少字符；防止一句话被切断。

下一步：**关键词检索**（已完成，见第 5 步）。

## 第 5 步：关键词检索（已完成）

这一步让程序在**不调用模型**的情况下，先从文档块里找资料。流程：

1. 用 `jieba` 把问题切成关键词；
2. 去掉“的、了、多少、几”等虚词；
3. 统计每个块命中了哪些关键词，按出现次数和关键词长度打分；
4. 返回得分最高的 1 到 2 块。

运行：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.search_demo
```

也可以换问题：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.search_demo "逾期一天多少钱？"
```

示例结果：

- “最多能借几本书？” → 第 1 块（借阅数量、借阅期限）
- “逾期一天多少钱？” → 第 2 块（逾期与赔偿）
- “被借出的书能预约几本？” → 第 2 块（预约）

这一步的局限：它只会做**字面匹配**。如果用户问“罚金怎么算”，而文档里写的是“逾期与赔偿”，可能就匹配不好。这个问题在下一步用 embedding 解决（见第 6 步）。

## 第 6 步：embedding 向量检索（已完成）

关键词检索只认字面；embedding 会把每段文字变成一串数字（向量）。**意思越接近，向量越接近**。判断两个向量有多接近，常用余弦相似度（cosine similarity）。

这一步用本地模型 `BAAI/bge-small-zh-v1.5`（ONNX），不调用云端 API，也不需要额外 Key。第一次运行会下载约 90MB 模型到 `models/`，之前已经下载好了，之后直接用缓存。

运行：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.vector_search_demo
```

也可以换问题：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.vector_search_demo "最多能借几本书？"
```

示例结果：

- “罚金怎么算？” → 第 2 块（相似度 0.4585），第 1 块（0.3740）
- “最多能借几本书？” → 第 1 块（0.6271），第 2 块（0.5693）
- “逾期一天多少钱？” → 第 2 块（0.6436），第 1 块（0.5027）

这次成功了：即使“罚金”两个字没有出现在原文里，向量检索也能把“逾期与赔偿”排到第一。

这一步仍然只做检索；让 Agent 基于检索结果回答见第 7 步。

## 第 7 步：把检索接进 Agent（已完成）

现在 Agent 有三个工具：

- `get_current_time`
- `calculate`
- `search_library_rules`：在《星河图书馆借阅规则》里做向量检索

系统提示词要求：问图书馆规则时先检索，只根据检索结果回答，在末尾标注来源；如果检索结果没有直接依据，就明确说找不到。

运行单次问答：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.tool_loop "罚金怎么算？"
```

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.tool_loop "最多能借几本书？"
```

也可以继续用多轮聊天：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.chat
```

然后输入“罚金怎么算？”。

示例结果：

```text
用户：罚金怎么算？

[第 1 步] 模型决定调用 1 个工具
  调用：search_library_rules({"query": "逾期罚金怎么算", "top_k": 2})
  ...

助手：逾期罚金：每天每本 0.5 元，单本最高 20 元；丢失图书按原价赔偿。

来源：逾期与赔偿
```

它也会在不知道时说不确定：

```text
用户：图书馆有 Wi-Fi 吗？
...
助手：在《星河图书馆借阅规则》中没有找到相关说明。
```

注意：检索和 embedding 都在本地完成；最终回答仍然由 DeepSeek API 生成。

## 第 8 步：小评测：整篇文档 vs RAG（已完成）

准备 7 个问题：6 个能从文档回答，1 个（Wi-Fi）文档里没有。每个问题分别跑两种方案，使用同一个模型和同一套回答指令：

- **直接全文**：把 315 字文档整篇放进提示词；
- **RAG top1**：只把向量检索得分最高的 1 个块放进提示词。

运行：

```powershell
.\.venv\Scripts\python.exe -m agent_learning.scripts.eval_compare
```

刚才的结果：

```text
=== 汇总 ===
直接全文     通过=7/7 | 总 tokens=2106 | LLM 时间=3.67s | 检索时间=0.00s
RAG top1     通过=7/7 | 总 tokens=1355 | LLM 时间=3.07s | 检索时间=0.08s
```

结论：

- 在这个只有 315 字的示例文档上，两种方案都 7/7；
- RAG 少用了约 36% 的 tokens，但增加了 0.08 秒检索时间；
- 文档很小时，直接全文更简单，也足够；文档变大、变多时，直接全文会装不下或太贵，RAG 的优势才会明显。

注意：这里的通过标准是“答案里是否包含预期关键词”，是一个很粗的自动检查；真实评测还需要判断答案是否忠实于原文、引用是否正确、该拒答时是否拒答。

## 常见问题

| 现象 | 处理 |
|---|---|
| `[配置错误] 缺少 LLM_API_KEY` | `.env` 不在项目根目录，或 Key 还是 `your_api_key_here` |
| `AuthenticationError` / 401 | Key 填错、过期或被删除，重新创建 |
| `Insufficient Balance` / 402 | 账号余额不足，去平台充值 |
| 连接超时 / DNS 错误 | 检查网络；换一个可访问的 OpenAI 兼容平台 |
| `ModuleNotFoundError` | 没有用 `.venv` 里的 Python，确认命令是 `.\.venv\Scripts\python.exe -m ...` |
| `chat` 里第二问不记得第一问 | 确认两次输入在同一个 `chat` 进程里；输入 `/history` 看 messages 是否包含两轮对话；重新启动程序或执行 `/reset` 会清空记忆 |
| 中文乱码 | 在 PowerShell 先执行 `chcp 65001`，或设置 `$env:PYTHONUTF8='1'` |

## 项目结构

```text
agent-learning/
├── .env                  # 你的 API Key（不要提交）
├── .env.example          # 配置模板
├── .gitignore
├── README.md
├── requirements.txt
├── .venv/                # 已创建，后续都用它
├── data/
│   └── library_rules.md     # RAG 示例文档
├── docs/
│   └── 学习笔记.md          # 阶段 1 学习笔记
├── models/                  # 本地 embedding 模型缓存（约 90MB，已忽略）
├── tests/
│   ├── test_tools.py        # 工具测试
│   ├── test_agent_memory.py # 记忆测试
│   ├── test_rag.py          # 切块与关键词检索测试
│   └── test_embeddings.py   # 向量检索测试
└── agent_learning/
    ├── __init__.py
    ├── config.py         # 读取 .env
    ├── llm.py            # Chat Completions 封装
    ├── tools.py          # 时间、计算器工具，JSON Schema，参数校验
    ├── agent.py          # 手写 function calling 循环 + AgentSession
    ├── rag.py            # 读文档、切块、关键词检索、向量检索
    ├── embeddings.py     # 本地 embedding 模型封装
    └── scripts/
        ├── __init__.py
        ├── check_llm.py           # 第 1 步检查脚本
        ├── tool_loop.py           # 第 2 步单次问答演示
        ├── chat.py                # 第 3 步多轮对话
        ├── chunk_demo.py          # 第 4 步切块演示
        ├── search_demo.py         # 第 5 步关键词检索演示
        ├── vector_search_demo.py  # 第 6 步向量检索演示
        └── eval_compare.py        # 第 8 步全文 vs RAG 小评测
```

后续要安装新包时，用：

```powershell
.\.venv\Scripts\python.exe -m pip install <包名>
```

## 接下来的练习

1. 运行 `eval_compare`，看两种方案的通过数、tokens 和时间；
2. 把 RAG 的 `top_k` 改成 2 再对比：这份文档只有两块，会变成几乎把全文发过去；
3. 自己往 `CASES` 里加 2 到 3 个问题，观察自动检查是否合理。

下一小步：把 Agent 封装成 FastAPI 的 HTTP 服务。
