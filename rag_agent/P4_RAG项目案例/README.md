# 🚀 LangChain RAG 智能客服系统 — 从零入门指南

> 本教程假设你**从未接触过 LangChain**，将从零开始，逐文件、逐知识点讲解这个 RAG 项目的每一个细节。

---

## 📖 目录

1. [背景知识：LangChain 是什么？](#1-背景知识langchain-是什么)
2. [背景知识：RAG 是什么？](#2-背景知识rag-是什么)
3. [项目总览：我们做了什么？](#3-项目总览我们做了什么)
4. [核心概念逐个击破](#4-核心概念逐个击破)
   - [4.1 Document（文档对象）](#41-document文档对象)
   - [4.2 Text Splitter（文本分割器）](#42-text-splitter文本分割器)
   - [4.3 Embedding（向量化/嵌入）](#43-embedding向量化嵌入)
   - [4.4 Vector Store（向量数据库）](#44-vector-store向量数据库)
   - [4.5 Retriever（检索器）](#45-retriever检索器)
   - [4.6 Prompt Template（提示词模板）](#46-prompt-template提示词模板)
   - [4.7 Chat Model（对话模型）](#47-chat-model对话模型)
   - [4.8 LCEL：LangChain 表达式语言](#48-lcellangchain-表达式语言)
   - [4.9 RunnablePassthrough（透传组件）](#49-runnablepassthrough透传组件)
   - [4.10 RunnableLambda（自定义函数包装器）](#410-runnablelambda自定义函数包装器)
   - [4.11 StrOutputParser（字符串输出解析器）](#411-stroutputparser字符串输出解析器)
   - [4.12 RunnableWithMessageHistory（带历史记录的链）](#412-runnablewithmessagehistory带历史记录的链)
   - [4.13 BaseChatMessageHistory（对话历史存储）](#413-basechatmessagehistory对话历史存储)
5. [逐文件源码解析](#5-逐文件源码解析)
   - [5.1 config_data.py — 配置中心](#51-config_datapy--配置中心)
   - [5.2 knowledge_base.py — 知识库服务](#52-knowledge_basepy--知识库服务)
   - [5.3 vector_stores.py — 向量存储服务](#53-vector_storespy--向量存储服务)
   - [5.4 file_history_store.py — 对话历史存储](#54-file_history_storepy--对话历史存储)
   - [5.5 rag.py — RAG 核心链](#55-ragpy--rag-核心链)
   - [5.6 app_file_uploader.py — 知识库上传页面](#56-app_file_uploaderpy--知识库上传页面)
   - [5.7 app_qa.py — 智能问答页面](#57-app_qapy--智能问答页面)
6. [数据流全景图](#6-数据流全景图)
7. [如何运行本项目](#7-如何运行本项目)
8. [知识点速查表](#8-知识点速查表)

---

## 1. 背景知识：LangChain 是什么？

**LangChain** 是一个用于构建**大语言模型（LLM）应用**的框架。你可以把它想象成一个"工具箱"——它帮你把 LLM 和外部数据、工具、记忆等能力串联起来。

### 为什么需要 LangChain？

单独使用 LLM 有两个致命局限：

| 局限 | 问题 | LangChain 的解决方案 |
|------|------|---------------------|
| **知识截止日期** | 模型训练有截止日期，不知道训练后的新信息 | 通过"检索器"读取外部知识库 |
| **无记忆** | 每次对话都是独立的，记不住上一轮说了什么 | 通过"对话历史"组件记住上下文 |

### LangChain 的模块划分

```
LangChain
├── langchain-core        ← 核心抽象：Document、Prompt、Chain、Message 等
├── langchain-community   ← 第三方集成：各种模型、向量库的适配器
├── langchain-chroma      ← ChromaDB 向量数据库的适配器
└── langchain-text-splitters ← 文本分割工具
```

---

## 2. 背景知识：RAG 是什么？

**RAG = Retrieval Augmented Generation（检索增强生成）**

### 一句话理解

> 让 LLM **先查资料，再回答问题**。就像开卷考试 vs 闭卷考试。

### RAG 的四个步骤

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  ① 加载文档   │ ──→ │  ② 分割文本   │ ──→ │  ③ 向量化存储  │ ──→ │  ④ 检索+生成  │
│  (Load)       │     │  (Split)      │     │  (Embed&Store)│     │  (Retrieve    │
│              │     │              │     │              │     │   & Generate) │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

- **步骤①-③**：发生在"知识入库"阶段（对应本项目的 `app_file_uploader.py`）
- **步骤④**：发生在"用户提问"阶段（对应本项目的 `app_qa.py`）

### 类比理解

| 传统 LLM | RAG |
|----------|-----|
| 闭卷考试，只能凭记忆回答 | 开卷考试，可以先翻书再回答 |
| 可能胡编乱造（幻觉） | 有据可查，回答更准确 |
| 无法获取新知识 | 随时更新知识库即可 |

---

## 3. 项目总览：我们做了什么？

本项目是一个**服装行业的智能客服系统**，包含两个功能：

```mermaid
graph LR
    A[知识文档 TXT] -->|app_file_uploader.py| B[(ChromaDB 向量数据库)]
    C[用户提问] -->|app_qa.py| D[RAG 链]
    B -->|检索相关文档| D
    D -->|生成回答| E[用户看到答案]
    F[对话历史文件] -->|加载历史| D
    D -->|保存历史| F
```

- **知识库管理**：上传洗涤养护、尺码推荐、颜色搭配等 TXT 文档
- **智能问答**：用户提问后，系统检索相关文档片段，结合对话历史，生成专业回答

---

## 4. 核心概念逐个击破

### 4.1 Document（文档对象）

**是什么**：LangChain 中表示"一段文本 + 它的元数据"的数据结构。

```python
from langchain_core.documents import Document

# 一个 Document 包含两部分：
doc = Document(
    page_content="身高155-165cm，体重75-95斤，建议尺码S。",  # ← 文本内容
    metadata={"source": "尺码推荐.txt", "create_time": "2025-01-01"}  # ← 元数据（来源、时间等）
)
```

**在本项目中的位置**：`rag.py` 中 `format_document` 函数接收的就是 `list[Document]`。

---

### 4.2 Text Splitter（文本分割器）

**是什么**：把长文本切成小块的"切菜刀"。

**为什么需要**：
- LLM 的上下文窗口有限（一次只能读几千字）
- 向量检索时，小块文本匹配更精准
- 太长会稀释语义，太短会丢失上下文

**本项目使用的分割器**：`RecursiveCharacterTextSplitter`

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,       # 每块最大 1000 个字符
    chunk_overlap=100,     # 相邻两块重叠 100 个字符（防止语义被切断）
    separators=["\n\n", "\n", "。", "！", "？", " ", ""],  # 分割优先级
)
```

**separators 的工作原理**（递归分割）：
```
先尝试用 "\n\n" 分割 → 如果分出来的块还是太大 →
再尝试用 "\n" 分割   → 如果还太大 →
再尝试用 "。" 分割   → ... 以此类推，直到最后用 ""（逐字符分割）
```

**chunk_overlap 的作用**：
```
原文：ABCDEFGHIJKLMNOPQRSTUVWXYZ
块1：ABCDEFGHIJ   ─┐
块2：    FGHIJKLMNOP  ├── FGHIJ 是重叠部分，保证语义不丢失
块3：        KLMNOPQRSTUV ─┘
```

---

### 4.3 Embedding（向量化/嵌入）

**是什么**：把一段文字转换成一串数字（向量）的过程。

**类比理解**：
- 文字 → Embedding 模型 → 一长串数字（如 `[0.12, -0.34, 0.56, ..., 0.78]`）
- 语义相近的文字 → 向量在空间中距离相近
- 语义无关的文字 → 向量在空间中距离很远

```
"羊毛衫怎么洗" → [0.1, 0.3, -0.2, ...]
"羊毛护理方法" → [0.2, 0.2, -0.1, ...]   ← 向量相近，语义相关
"今天天气不错" → [0.8, -0.5, 0.7, ...]   ← 向量很远，语义无关
```

**本项目使用的 Embedding 模型**：阿里云 DashScope 的 `text-embedding-v4`

```python
from langchain_community.embeddings import DashScopeEmbeddings

embedding = DashScopeEmbeddings(model="text-embedding-v4")
```

---

### 4.4 Vector Store（向量数据库）

**是什么**：专门存储和搜索"向量"的数据库。

**为什么不用普通数据库**：
- 普通数据库：`SELECT * WHERE name = '羊毛衫'` → 精确匹配
- 向量数据库：`找到和"羊毛衫怎么洗"语义最相似的文本` → 语义搜索

**本项目使用的向量库**：ChromaDB（轻量级，适合本地开发）

```python
from langchain_chroma import Chroma

vector_store = Chroma(
    collection_name="rag",           # 表名（类似 MySQL 的 table）
    embedding_function=embedding,    # 用于将文本转为向量的模型
    persist_directory="./chroma_db", # 数据持久化到本地的路径
)
```

**ChromaDB 的数据存储方式**：
```
chroma_db/
└── chroma.sqlite3  ← 一个 SQLite 文件，存储了所有向量和元数据
```

---

### 4.5 Retriever（检索器）

**是什么**：向量数据库的"搜索接口"。

**工作原理**：
1. 将用户的问题向量化
2. 在向量数据库中找最相似的 k 个文档
3. 返回这些文档

```python
retriever = vector_store.as_retriever(
    search_kwargs={"k": 1}  # 返回最相似的 1 个文档
)

# 用户问："我180斤穿什么尺码？"
# 问题向量化 → 在 Chroma 中搜索 → 返回最相关文档
result = retriever.invoke("我的体重180斤，尺码推荐")
# 返回：[Document(page_content="身高：180-190cm，体重：180-210斤，建议尺码4XL。", ...)]
```

---

### 4.6 Prompt Template（提示词模板）

**是什么**：一个"填空题"模板，动态填入不同内容发送给 LLM。

**本项目的模板**：

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "以我提供的已知参考资料为主，简洁和专业的回答用户问题。参考资料:{context}。"),
    ("system", "并且我提供用户的对话历史记录，如下："),
    MessagesPlaceholder("history"),  # ← 占位符，后续会被真实的历史消息替换
    ("user", "请回答用户提问：{input}"),
])
```

**`{context}`、`{input}` 是变量**，运行时会被替换：

```
实际发送给 LLM 的内容：
┌──────────────────────────────────────────────┐
│ [system] 以我提供的已知参考资料为主，简洁和   │
│          专业的回答用户问题。参考资料：        │
│          身高180-190cm，体重180-210斤，建议   │
│          尺码4XL。                            │
│ [system] 并且我提供用户的对话历史记录，如下：  │
│ [history] 用户: 你好                          │
│           AI: 你好，有什么可以帮助你？         │
│ [user]    请回答用户提问：我180斤穿什么尺码？  │
└──────────────────────────────────────────────┘
```

**关于 MessagesPlaceholder**：
- 对话历史消息数量不固定（可能 0 条，也可能 10 条）
- 用 `MessagesPlaceholder("history")` 占位，运行时动态插入

---

### 4.7 Chat Model（对话模型）

**是什么**：真正调用 LLM 的组件。

**本项目使用的模型**：阿里云通义千问 `qwen3-max`

```python
from langchain_community.chat_models.tongyi import ChatTongyi

chat_model = ChatTongyi(model="qwen3-max")
```

**两种模型的区别**（LangChain 中的分类）：

| 类型 | 类名 | 输入 | 输出 |
|------|------|------|------|
| LLM | `LLM` | 纯文本字符串 | 纯文本字符串 |
| Chat Model | `ChatModel` | 消息列表（system/user/assistant） | 消息对象 |

本项目用的是 Chat Model，因为它支持 system/user/assistant 多角色对话。

---

### 4.8 LCEL：LangChain 表达式语言

**是什么**：用 `|`（管道符）把多个组件串联起来，像水管一样。

**类比 Linux 管道**：
```bash
cat file.txt | grep "关键词" | sort | head -5
# 数据流向：读取文件 → 过滤 → 排序 → 取前5行
```

**LangChain 中的用法**：
```python
chain = 步骤1 | 步骤2 | 步骤3 | 步骤4

# 数据流过每个步骤，每个步骤的输出是下一个步骤的输入
result = chain.invoke({"input": "用户问题"})
```

**本项目的链**：
```python
chain = (
    {
        "input": RunnablePassthrough(),
        "context": RunnableLambda(...) | retriever | format_document
    }
    | RunnableLambda(...)
    | prompt_template
    | chat_model
    | StrOutputParser()
)
```

---

### 4.9 RunnablePassthrough（透传组件）

**是什么**：一个"透明管道"——数据进来，原样出去，不做任何修改。

```python
from langchain_core.runnables import RunnablePassthrough

# 类比：一根直通水管，水怎么进来就怎么出去
passthrough = RunnablePassthrough()
result = passthrough.invoke("hello")  # 返回 "hello"，不变
```

**在本项目中的作用**：
```python
{
    "input": RunnablePassthrough(),   # ← 用户输入原样保留
    "context": ...                    # ← 同时去检索知识库
}
# 结果：{"input": "我180斤穿什么尺码？", "context": "检索到的文档..."}
```

这里 `RunnablePassthrough` 让用户输入既作为 `input` 传给 LLM，又作为检索词去查向量库。

---

### 4.10 RunnableLambda（自定义函数包装器）

**是什么**：把普通 Python 函数包装成 LangChain 可以串联的组件。

```python
from langchain_core.runnables import RunnableLambda

# 普通函数
def add_exclamation(text: str) -> str:
    return text + "!!!"

# 包装成 LangChain 组件
add_exclamation_runnable = RunnableLambda(add_exclamation)

# 现在可以串联了
chain = RunnablePassthrough() | add_exclamation_runnable
chain.invoke("hello")  # 返回 "hello!!!"
```

**在本项目中的使用**：
```python
# 1. 从输入字典中提取问题文本
RunnableLambda(format_for_retriever)  # {"input": "xxx"} → "xxx"

# 2. 重组字典以匹配 prompt 模板的变量
RunnableLambda(format_for_prompt_template)  # 字段重命名
```

---

### 4.11 StrOutputParser（字符串输出解析器）

**是什么**：把 LLM 返回的消息对象提取成纯字符串。

**为什么需要**：
```python
# LLM 返回的是一个 AIMessage 对象
response = chat_model.invoke("你好")
# 返回：AIMessage(content="你好！有什么可以帮助你的？")

# 加上 StrOutputParser 后，直接拿到字符串
chain = chat_model | StrOutputParser()
response = chain.invoke("你好")
# 返回："你好！有什么可以帮助你的？"  （纯字符串）
```

---

### 4.12 RunnableWithMessageHistory（带历史记录的链）

**是什么**：给链加上"记忆"——自动加载历史对话，并在回答后保存新消息。

**核心逻辑**：
```python
from langchain_core.runnables import RunnableWithMessageHistory

conversation_chain = RunnableWithMessageHistory(
    chain,                    # 原始链
    get_history,              # ← 获取历史记录的函数
    input_messages_key="input",    # ← 输入中哪个字段是"用户消息"
    history_messages_key="history", # ← 历史消息要填入 prompt 模板的哪个变量
)
```

**工作流程**：
```
用户提问 → get_history("user_001") 加载历史 → 注入到 prompt 的 {history} 位置
→ LLM 生成回答 → 自动保存新消息到历史 → 返回回答
```

---

### 4.13 BaseChatMessageHistory（对话历史存储）

**是什么**：LangChain 定义的历史记录"接口规范"。

**它规定了三个必须实现的方法**：

| 方法 | 作用 |
|------|------|
| `messages` | 读取所有历史消息 |
| `add_messages(messages)` | 添加新消息 |
| `clear()` | 清空历史 |

**本项目自定义了文件存储实现**（见 `file_history_store.py`），把历史存为 JSON 文件：

```
chat_history/
└── user_001    ← JSON 文件，存储该用户的对话历史
```

---

## 5. 逐文件源码解析

### 5.1 config_data.py — 配置中心

```python
# 所有可调参数集中管理，方便修改

md5_path = "./md5.text"              # MD5 去重记录文件

# ChromaDB 配置
collection_name = "rag"              # 向量库的"表名"
persist_directory = "./chroma_db"    # 向量库存储路径

# 文本分割参数
chunk_size = 1000                    # 每块最多 1000 字符
chunk_overlap = 100                  # 块之间重叠 100 字符
separators = ["\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""]
max_split_char_number = 1000         # 超过此长度才分割

# 检索参数
similarity_threshold = 1             # 返回最相似的 1 个文档

# 模型配置
embedding_model_name = "text-embedding-v4"  # 向量化模型
chat_model_name = "qwen3-max"               # 对话模型

# 会话配置
session_config = {
    "configurable": {"session_id": "user_001"}
}
```

---

### 5.2 knowledge_base.py — 知识库服务

**核心类**：`KnowledgeBaseService`

```python
class KnowledgeBaseService(object):
    def __init__(self):
        # ① 创建 Chroma 向量库连接
        self.chroma = Chroma(...)

        # ② 创建文本分割器
        self.spliter = RecursiveCharacterTextSplitter(...)

    def upload_by_str(self, data: str, filename):
        # ③ MD5 去重检查
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "[跳过]内容已经存在知识库中"

        # ④ 文本分割（超过阈值才分割）
        if len(data) > config.max_split_char_number:
            knowledge_chunks = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        # ⑤ 添加元数据
        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "小曹",
        }

        # ⑥ 向量化并存入数据库
        self.chroma.add_texts(knowledge_chunks, metadatas=[metadata])

        # ⑦ 记录 MD5，防止重复入库
        save_md5(md5_hex)
        return "[成功]内容已经成功载入向量库"
```

**MD5 去重机制**：
```
上传文件 → 计算 MD5 → 查 md5.text 中有没有记录
├── 有 → 跳过，返回"已存在"
└── 没有 → 入库 → 写入 MD5 记录
```

---

### 5.3 vector_stores.py — 向量存储服务

**核心类**：`VectorStoreService`

```python
class VectorStoreService(object):
    def __init__(self, embedding):
        # 接收外部传入的 embedding 模型（依赖注入）
        self.embedding = embedding
        self.vector_store = Chroma(...)

    def get_retriever(self):
        # 返回检索器，search_kwargs={"k": 1} 表示只返回最相似的1个文档
        return self.vector_store.as_retriever(
            search_kwargs={"k": config.similarity_threshold}
        )
```

**设计要点**：embedding 模型从外部传入，而不是在类内部创建，这样更灵活（可以换不同的 embedding 模型）。

---

### 5.4 file_history_store.py — 对话历史存储

**核心类**：`FileChatMessageHistory`

```python
class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, session_id, storage_path):
        self.session_id = session_id
        self.file_path = os.path.join(storage_path, session_id)  # 如 ./chat_history/user_001

    @property
    def messages(self) -> list[BaseMessage]:
        # 从文件读取历史消息
        with open(self.file_path, "r") as f:
            messages_data = json.load(f)
            return messages_from_dict(messages_data)  # 字典 → 消息对象

    def add_messages(self, messages):
        # 合并新旧消息，写入文件
        all_messages = list(self.messages) + list(messages)
        new_messages = [message_to_dict(m) for m in all_messages]  # 消息对象 → 字典
        with open(self.file_path, "w") as f:
            json.dump(new_messages, f)

    def clear(self):
        # 清空历史
        with open(self.file_path, "w") as f:
            json.dump([], f)
```

**数据格式**（JSON 文件内容示例）：
```json
[
    {
        "type": "human",
        "data": {"content": "针织毛衣如何保养？", "type": "human"}
    },
    {
        "type": "ai",
        "data": {"content": "针织毛衣建议手洗，水温≤25℃...", "type": "ai"}
    }
]
```

**关键函数说明**：

| 函数 | 方向 | 作用 |
|------|------|------|
| `message_to_dict()` | 消息对象 → 字典 | 存入文件前序列化 |
| `messages_from_dict()` | 字典 → 消息对象 | 从文件读取后反序列化 |
| `get_history(session_id)` | 工厂函数 | 根据 session_id 创建对应的历史对象 |

---

### 5.5 rag.py — RAG 核心链

这是整个项目最核心的文件，让我们逐段拆解。

#### 5.5.1 初始化

```python
class RagService(object):
    def __init__(self):
        # ① 创建向量检索服务
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model="text-embedding-v4")
        )

        # ② 创建提示词模板
        self.prompt_template = ChatPromptTemplate.from_messages([...])

        # ③ 创建对话模型
        self.chat_model = ChatTongyi(model="qwen3-max")

        # ④ 构建链
        self.chain = self.__get_chain()
```

#### 5.5.2 构建链 `__get_chain()`

```python
def __get_chain(self):
    retriever = self.vector_service.get_retriever()

    # 辅助函数：格式化检索到的文档
    def format_document(docs: list[Document]):
        if not docs:
            return "无相关参考资料"
        formatted_str = ""
        for doc in docs:
            formatted_str += f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n\n"
        return formatted_str

    # 辅助函数：从输入字典提取问题文本
    def format_for_retriever(value: dict) -> str:
        return value["input"]

    # 辅助函数：重组字典以匹配 prompt 模板的变量名
    def format_for_prompt_template(value):
        return {
            "input": value["input"]["input"],
            "context": value["context"],
            "history": value["input"]["history"]
        }

    # ====== 核心链 ======
    chain = (
        # 第一步：并行处理 input 和 context
        {
            "input": RunnablePassthrough(),
            "context": RunnableLambda(format_for_retriever) | retriever | format_document
        }
        # 第二步：重组数据格式
        | RunnableLambda(format_for_prompt_template)
        # 第三步：填入 prompt 模板
        | self.prompt_template
        # 第四步：调用 LLM
        | self.chat_model
        # 第五步：提取纯文本
        | StrOutputParser()
    )

    # 包装上对话历史管理
    conversation_chain = RunnableWithMessageHistory(
        chain,
        get_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    return conversation_chain
```

#### 5.5.3 链的执行流程（图解）

```
用户输入: {"input": "我180斤穿什么尺码？"}

        │
        ▼
┌───────────────────────────────────────────────┐
│ 第一步：并行处理                                │
│                                               │
│  "input": RunnablePassthrough()               │
│      → 原样保留 {"input": "我180斤穿什么尺码？"} │
│                                               │
│  "context":                                   │
│      format_for_retriever → "我180斤穿什么尺码？"│
│      → retriever（向量检索）                    │
│      → format_document（格式化）                │
│      → "文档片段：身高180-190cm，体重180-210斤..." │
│                                               │
│  结果: {"input": {...}, "context": "文档片段..."} │
└───────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────┐
│ 第二步：format_for_prompt_template             │
│  重组为: {"input": "我180斤...",              │
│           "context": "文档片段...",            │
│           "history": [...]}                   │
└───────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────┐
│ 第三步：prompt_template 填入变量               │
│  system: 参考资料:{context}                    │
│  history: {history}                            │
│  user: {input}                                │
└───────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────┐
│ 第四步：chat_model (qwen3-max) 生成回答        │
│  返回: AIMessage(content="根据您的体重...")     │
└───────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────┐
│ 第五步：StrOutputParser 提取纯文本             │
│  返回: "根据您的体重180斤，建议尺码4XL..."      │
└───────────────────────────────────────────────┘
```

---

### 5.6 app_file_uploader.py — 知识库上传页面

```python
# Streamlit 工作原理：每次页面交互（点击、上传），整个脚本从头执行一遍

st.title("知识库更新服务")

# st.file_uploader：文件上传组件
uploader_file = st.file_uploader("请上传TXT文件", type=['txt'])

# st.session_state：一个字典，在页面刷新时保持数据不丢失
if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()  # ← 只创建一次

if uploader_file is not None:
    text = uploader_file.getvalue().decode("utf-8")  # bytes → 字符串
    result = st.session_state["service"].upload_by_str(text, uploader_file.name)
    st.write(result)  # 显示处理结果
```

**Streamlit 关键概念**：

| 概念 | 说明 |
|------|------|
| `st.file_uploader` | 文件上传组件，返回上传的文件对象 |
| `st.session_state` | 跨页面刷新的"全局字典"，避免重复创建对象 |
| `st.spinner` | 显示加载动画，给用户反馈 |
| 脚本重执行 | 每次交互，整个 .py 文件从头执行，所以需要 session_state 保持状态 |

---

### 5.7 app_qa.py — 智能问答页面

```python
st.title("智能客服")

# 初始化消息列表（只执行一次）
if "message" not in st.session_state:
    st.session_state["message"] = [
        {"role": "assistant", "content": "你好，有什么可以帮助你？"}
    ]

# 初始化 RAG 服务（只执行一次）
if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()

# 渲染所有历史消息
for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# 用户输入框
prompt = st.chat_input()

if prompt:
    # 显示用户消息
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    # 流式调用 RAG 链
    res_stream = st.session_state["rag"].chain.stream(
        {"input": prompt},
        config.session_config
    )

    # 流式输出 AI 回答
    st.chat_message("assistant").write_stream(res_stream)
```

**流式输出（stream）vs 普通调用（invoke）**：

| 方式 | 行为 | 用户体验 |
|------|------|----------|
| `chain.invoke()` | 等全部生成完再返回 | 用户等待，然后一次性看到全部回答 |
| `chain.stream()` | 生成一个词就返回一个词（yield） | 像 ChatGPT 一样逐字显示 |

---

## 6. 数据流全景图

### 知识入库流程（app_file_uploader.py）

```
用户上传 TXT 文件
    │
    ▼
读取文件内容 (bytes → str)
    │
    ▼
计算 MD5 → 查重
    ├── 已存在 → 跳过
    └── 新文件
        │
        ▼
    RecursiveCharacterTextSplitter 分割文本
        │
        ▼
    DashScopeEmbeddings 向量化
        │
        ▼
    Chroma.add_texts() 存入向量库
        │
        ▼
    保存 MD5 记录
```

### 问答流程（app_qa.py）

```
用户输入问题
    │
    ▼
RunnableWithMessageHistory 加载历史对话
    │
    ▼
┌── 并行处理 ──────────────────────────┐
│ ① input: RunnablePassthrough 原样保留 │
│ ② context: 问题 → 检索器 → 格式化文档  │
└──────────────────────────────────────┘
    │
    ▼
format_for_prompt_template 重组数据
    │
    ▼
ChatPromptTemplate 填入变量
    │
    ▼
ChatTongyi (qwen3-max) 生成回答
    │
    ▼
StrOutputParser 提取纯文本
    │
    ▼
RunnableWithMessageHistory 保存新消息
    │
    ▼
Streamlit 流式显示给用户
```

---

## 7. 如何运行本项目

### 环境准备

```bash
# 安装依赖
pip install streamlit langchain langchain-core langchain-community langchain-chroma langchain-text-splitters

# 配置阿里云 DashScope API Key（环境变量）
export DASHSCOPE_API_KEY="你的API密钥"
```

### 启动服务

```bash
# 终端1：启动知识库上传页面（端口 8501）
streamlit run app_file_uploader.py

# 终端2：启动智能问答页面（端口 8502）
streamlit run app_qa.py
```

### 使用步骤

1. 打开上传页面，上传 `data/` 目录下的 TXT 文件
2. 打开问答页面，输入问题（如"我180斤穿什么尺码？"）
3. 系统检索知识库，生成专业回答

---

## 8. 知识点速查表

| 知识点 | 所属模块 | 一句话解释 |
|--------|----------|-----------|
| `Document` | langchain-core | 文本内容 + 元数据的容器 |
| `RecursiveCharacterTextSplitter` | langchain-text-splitters | 把长文本递归切成小块 |
| `Embeddings` | langchain-community | 把文字变成数字向量 |
| `Chroma` | langchain-chroma | 向量数据库，存储和搜索向量 |
| `as_retriever()` | langchain-chroma | 把向量库变成"检索器" |
| `ChatPromptTemplate` | langchain-core | 带变量的提示词模板 |
| `MessagesPlaceholder` | langchain-core | 为不固定数量的消息预留位置 |
| `ChatTongyi` | langchain-community | 通义千问对话模型 |
| `\|` (管道符) | LCEL | 把多个组件串联成链 |
| `RunnablePassthrough` | langchain-core | 数据原样通过，不做修改 |
| `RunnableLambda` | langchain-core | 把普通函数包装成链的一部分 |
| `StrOutputParser` | langchain-core | 把 LLM 消息对象提取成纯字符串 |
| `RunnableWithMessageHistory` | langchain-core | 给链加上"记忆"能力 |
| `BaseChatMessageHistory` | langchain-core | 对话历史存储的接口规范 |
| `message_to_dict` | langchain-core | 消息对象 → 可序列化的字典 |
| `messages_from_dict` | langchain-core | 字典 → 消息对象 |
| `st.session_state` | Streamlit | 页面刷新时保持数据不丢失 |
| `stream()` | LCEL | 流式输出，逐词返回 |
| `invoke()` | LCEL | 一次性返回完整结果 |
| MD5 去重 | 标准库 hashlib | 防止相同内容重复入库 |
| 依赖注入 | 设计模式 | embedding 从外部传入，而非硬编码 |

---

## 📚 推荐学习路径

```
1. 先理解 RAG 的概念（开卷考试 vs 闭卷考试）
     ↓
2. 理解 Document + Text Splitter + Embedding + Vector Store（数据入库）
     ↓
3. 理解 Retriever + Prompt Template + Chat Model（检索+生成）
     ↓
4. 理解 LCEL 的 | 管道符（如何串联组件）
     ↓
5. 理解 RunnableWithMessageHistory（如何加记忆）
     ↓
6. 理解 Streamlit（如何做 Web 页面）
     ↓
7. 完整阅读 rag.py 中的链构建代码
```

---

> 💡 **学习建议**：不要试图一次性理解所有概念。建议先运行项目，看到效果，再回头对照代码理解每个概念。遇到不懂的，回到本文档对应章节查阅。