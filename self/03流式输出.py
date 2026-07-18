#1获取client对象
from platform import system

from httpx import stream
from openai import OpenAI, responses

client= OpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
#2.调用模型
response =client.chat.completions.create(
    model="qwen3.6-plus-2026-04-02",
    messages=[
        {"role":"system", "content":"你是一个软件开发师" },#设定角色
        {"role":"user","content":"告诉我今天是几号"}
    ],
    stream=True#流式输出的开关，默认关闭
)
#3处理结果
for chunk in response:
    if chunk.choices and chunk.choices[0].delta.content:
     print(chunk.choices[0].delta.content,
          end="  ",
          flush=True
     )


