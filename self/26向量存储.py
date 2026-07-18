from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import CSVLoader

from rag_agent.P4_RAG项目案例.app_file_uploader import result

vector_stores=InMemoryVectorStore(
    embedding=DashScopeEmbeddings()
)

csvLoader = CSVLoader(
    file_path="D:\langchain\data\info.csv",
    encoding="utf-8",
    source_column="source",
)
documents = csvLoader.load()

vector_stores.add_documents(
    documents=documents,
    ids=["id"+str(i) for i in range(1,len(documents)+1)]
)
vector_stores.delete(["id1","id2"])
result=vector_stores.similarity_search(
    query="python是不是简单容易",
    k=3
)
print(result)