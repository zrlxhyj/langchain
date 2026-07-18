from platform import system

from langchain.chains.question_answering.map_reduce_prompt import messages
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.messages import HumanMessage,SystemMessage

chat=ChatTongyi(model="qwen3-max")
#准备消息列表
messages=[
   # SystemMessage(content="你是一名边塞诗人"),
    ("system","你是一名诗人"),
    #("ai","内容"),
    #("human","内容"),
    HumanMessage(content="给我一首边塞诗")
]
#流式输出
for message in chat.stream(input=messages):
    print(message.content,end="",flush=True)