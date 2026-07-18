from langchain_community.embeddings import DashScopeEmbeddings


#不填模型参数，默认为text-embedings-v1
model=DashScopeEmbeddings()

#embed_query:单个嵌入
#embed——documents:多个嵌入

print(model.embed_query("杨静"))
print(model.embed_documents(["小明", "校长", "苹果"]))
