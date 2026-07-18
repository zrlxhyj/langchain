from langchain_community.document_loaders import JSONLoader

laoder=JSONLoader(
    file_path="D:\langchain\data\stu_json_lines.json",
    jq_schema=".name",
    text_content=False,     # 告知JSONLoader 我抽取的内容不是字符串
    json_lines=True         # 告知JSONLoader 这是一个JSONLines文件（每一行都是一个独立的标准JSON）
)

document = laoder.load()
print(document)