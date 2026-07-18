from langchain.prompts import PromptTemplate ,MessagesPlaceholder
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate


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

prompt_txt=chat_prompt_template.invoke({"history":history_data}).to_string()
model = ChatTongyi(model="qwen3-max")

res = model.invoke(prompt_txt)

print(res.content, type(res))
