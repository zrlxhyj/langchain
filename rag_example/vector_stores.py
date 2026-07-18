from re import search

import confige_data as config
from langchain_chroma import Chroma

class VectorStoresService(object):

    def __init__(self,emmbedding):
        "嵌入模型的传参数传递"
        self.emmbedding=emmbedding
        self.vector_store=Chroma(
            collection_name=config.collection_name,
            embedding_function=self.emmbedding,
            persist_directory=config.persist_directory,
        )
    def get_retriever(self):
        "返回向量检索器，方便加入chain"
        return self.vector_store.as_retriever(search_kwargs={"k":config.similarity_threshold})
if __name__ == '__main__':
    from langchain_community.embeddings import DashScopeEmbeddings
    retriever=VectorStoresService(DashScopeEmbeddings(model="text-embedding-v4")).get_retriever()
    res=retriever.invoke("体重180斤，尺码推荐")
    print(res)