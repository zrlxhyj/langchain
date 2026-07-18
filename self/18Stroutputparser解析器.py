from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models.tongyi import ChatTongyi

prompt=PromptTemplate.from_template(
    "孩子姓{fname},性比是{sex},请你起个名字"
)
parser=StrOutputParser()
model=ChatTongyi(model="qwen3-max")
#model生成的是AImessage类型，但是直接传给model作为接受不可以
#prompt的结果是promptValue类型
chain=prompt|model|parser|model

res=chain.invoke({"fname":"杨","sex":"女"})
print(res.content)