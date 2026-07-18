'''stream 可以用来完成网页'''

#streamlit机制：每次网页任何元素发生变化，整个程序会重新（从0开始）执行

import streamlit as st
from knowledge_base import KnowledgeBaseService
from rag_example.app_knowledge_base import result

#添加标题
st.title("知识库上传网站")

#添加文件上传服务
uploader_file=st.file_uploader(
    label="上传文件",
    type=['txt'],
    accept_multiple_files=False,
)
#Get_file_information
if'service' not in st.session_state:
    st.session_state["service"]=KnowledgeBaseService()
    #维护状态,只创建一次，比如先存第一个，再存第二个，不加这个语句还会从存第一个开始


if uploader_file is not None:
    file_name=uploader_file.name
    file_type=uploader_file.type
    file_size=uploader_file.size/1024#KB

    st.subheader(f"文件名：{file_name}")
    st.write(f"文件大小为：{file_size:.2f}KB 格式为：{file_type:}")

    #get-file-content(getvalues-->bytes,-->utf-8)
    txt=uploader_file.getvalue().decode('utf8')

    with st.spinner("加载中"):
      result=st.session_state["service"].upload_text(txt,file_name)
      print(result)


