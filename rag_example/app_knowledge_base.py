import streamlit as st
from knowledge_base import KnowledgeBaseService

# 初始化知识库服务（用缓存避免重复创建）
@st.cache_resource
def get_knowledge_base_service():
    return KnowledgeBaseService()

service = get_knowledge_base_service()

# 添加标题
st.title("知识库上传网站")

# 添加文件上传服务（支持多文件）
uploader_files = st.file_uploader(
    label="上传文件",
    type=['txt'],
    accept_multiple_files=True,
)

# 处理多个文件
if uploader_files:
    for uploader_file in uploader_files:
        file_name = uploader_file.name
        file_type = uploader_file.type
        file_size = uploader_file.size / 1024  # KB

        st.subheader(f"文件名：{file_name}")
        st.write(f"文件大小为：{file_size:.2f}KB  格式为：{file_type}")

        # 获取文件内容
        txt = uploader_file.getvalue().decode('utf-8')
        st.write(txt)

        # 存入向量知识库
        result = service.upload_by_str(txt, file_name)
        if "成功" in result:
            st.success(result)
        else:
            st.info(result)

        st.divider()

print("dsdsds")