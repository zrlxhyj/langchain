from langchain_core.prompts import PromptTemplate
from langchain_community.llms.tongyi import Tongyi


prompt_template=PromptTemplate.from_template(
    "邻居有个孩子，姓{fname},性别是{gender}，请你起个名字"
)
#prompt_txt=prompt_template.format(fname="周", gender="男")
model=Tongyi(model="qwen-max")

chain=prompt_template | model
res=chain.invoke(input={"fname":"周", "gender":"男"})
print(res)
