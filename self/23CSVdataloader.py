from langchain_community.document_loaders import CSVLoader

laoder = CSVLoader(
    file_path="D:\langchain\data\stu.csv",
    encoding="utf-8",
)

#批量加载（内存大适合）
document=laoder.load()
for doc in document:
 print(type(doc),doc)

#懒加载（一个一个加载）
# for item in laoder.lazy_load():
#   print(item)