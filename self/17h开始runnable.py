from langchain_core.prompts import PromptTemplate
from langchain_community.llms.tongyi import Tongyi

from rag_agent.P1_OpenAI库的基础使用.t2 import model

#提示词模板
prompt=PromptTemplate.from_template("你是一名助理")
model=Tongyi("model=qwen3-max")

chain=prompt|model
print(type(chain))