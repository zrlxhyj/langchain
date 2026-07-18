from os import name

from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain.chat_models.tongyi import ChatTongyi
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory


model =ChatTongyi(model="qwen3-max")
str=StrOutputParser()
prompt =ChatPromptTemplate.from_messages(
    [
        ("system", "你需要根据会话历史回应用户问题。对话历史："),
        MessagesPlaceholder("chat_history"),
        ("human", "请回答如下问题：{input}")
    ]
)
def print_prompt(full_prompt):
    print("="*20, full_prompt.to_string(), "="*20)
    return full_prompt
base_chain=prompt|print_prompt|model|str

store = {}      # key就是session，value就是InMemoryChatMessageHistory类对象
# 实现通过会话id获取InMemoryChatMessageHistory类对象
def get_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]

new_chain=RunnableWithMessageHistory(
    base_chain,
    get_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

if __name__=="__main__":
    session_config = {
        "configurable": {
            "session_id": "user_001"
        }
    }
    res = new_chain.invoke({"input": "小明有2个猫"}, session_config),
    print("第1次执行：", res),
    res = new_chain.invoke({"input": "小刚有1只狗"}, session_config),
    print("第2次执行：", res),
    res = new_chain.invoke({"input": "总共有几个宠物"}, session_config),
    print("第3次执行：", res)
