from langchain_community .llms.tongyi  import Tongyi
from win32trace import flush

model=Tongyi(model="qwen-max")

#调用模型
'''
res=model.invoke("你是谁")#一次性输出

print(res)'''

res=model.stream(input="给我讲个笑话")#流式输出

for v in res:
    print(v,end=" ",flush=True)