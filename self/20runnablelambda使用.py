from langchain_core.prompts import PromptTemplate
from langchain.chat_models.tongyi import ChatTongyi
from langchain_core.output_parsers import JsonOutputParser,StrOutputParser
from langchain_core.runnables import RunnableLambda

from rag_agent.P1_OpenAI库的基础使用.t2 import chain

json_parser = JsonOutputParser()
str_parser = StrOutputParser()

first_prompt = PromptTemplate.from_template(
    "姓{lastname},性别{gender}，帮我生成一个名字，不要额外信息"
)
second_prompt = PromptTemplate.from_template(
    "姓名{name},满分一百分，帮我打个分"
)

#这里需要把aimessage--->dict{"name":"value(这里是生成的姓名)"}
my_func = RunnableLambda(lambda ai_msg:{"name":ai_msg.content})

model = ChatTongyi(model="qwen3-max")

chain=first_prompt|model|my_func|second_prompt|model|str_parser#这里my_func可以换为(lambda ai_msg:{"name":ai_msg.content})
for chunk in chain.stream({"lastname":"杨","gender":"女"}):
    print(chunk,end="",flush=True)
