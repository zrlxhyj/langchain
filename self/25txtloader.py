from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter



laoder=TextLoader(
    file_path="D:\langchain\data\Python基础语法.txt",
    encoding="utf-8",
)
document=laoder.load()

splitter=RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    length_function=len,
)

split_docs = splitter.split_documents(document)
print(len(split_docs))
for doc in split_docs:
    print("="*20)
    print(doc)
    print("="*20)