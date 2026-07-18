import os
from openai import OpenAI

client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx"
    #api_key="sk-1f541202d5b44343a1707d5d0b253ba7",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",#可以切换为chatgpt
)

completion = client.chat.completions.create(
    # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
    model="deepseek-v3",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "告诉我1+1的结果"},
        #{"role": "tool","content":"我是专家"},
    ]#这是一个list列表
)
print(completion.model_dump_json())