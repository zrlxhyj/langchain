from langchain_core.output_parsers import JsonOutputParser,StrOutputParser
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.prompts import PromptTemplate


#实例化转化对象
json_parser = JsonOutputParser()#AImessage-->字典dict
str_parser = StrOutputParser()#AImessage-->字符串

#定义模型
model = ChatTongyi(model="qwen3-max")

first_prompt = PromptTemplate.from_template(
    "我邻居姓：{lastname}，刚生了{gender}，请帮忙起名字，"
    "并封装为JSON格式返回给我。要求key是name，value就是你起的名字，请严格遵守格式要求。"
)
second_prompt = PromptTemplate.from_template(
    "姓名是：{name},请你解析一下"
)

#model的结果是AIMessage类型，直接传给json_parser转化会错误，最好是先转化为字典类型
chain=first_prompt|model|json_parser|second_prompt|model|str_parser

res=chain.stream({"lastname":"周","gender":"男"})
for item in res:
    print(item,end="",flush=True)
