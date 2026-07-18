from langchain.prompts import PromptTemplate ,MessagesPlaceholder
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate

from rag_agent.P1_OpenAI库的基础使用.t2 import model

chat_prompt_template=ChatPromptTemplate.from_messages(
     [
         ("system","你是一名数学老师"),
         MessagesPlaceholder("history"),
         ("human","你再给他一个苹果，现在他有几个苹果"),
     ]
)

history_data=[
    ("human","小明现在什么都没有，我给了他一个苹果"),

    ("human", "我又给了他三个苹果"),

]
model=ChatTongyi(model="qwen3-max")
chain=chat_prompt_template|model

#res=chain.invoke({"history":history_data})
#print(res.content)

res1=chain.stream({"history":history_data})
for item in res1:
    print(item.content,end=" ",flush=True)
