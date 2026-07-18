#1获取client对象
from platform import system

from httpx import stream
from openai import OpenAI, responses

client= OpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
#2.调用模型
response =client.chat.completions.create(
    model="qwen3.6-plus",
    messages=[
        {"role":"system", "content":"你是一个软件开发师，简洁回答即可" },#设定角色
        {"role":"user","content":"告诉我今天是几号"}
    ]
)
#3处理结果
print(response.choices[0].message.content)

