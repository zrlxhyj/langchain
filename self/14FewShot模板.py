from langchain_core.prompts import PromptTemplate,FewShotPromptTemplate
from scripts.regsetup import examples
from langchain_community.llms.tongyi import Tongyi

prompt_template = PromptTemplate.from_template("单词：{word},反义词：{antiword}")

examples_data=[
    {"word":"大","antiword":"小"},
    {"word": "前", "antiword": "后"}
]

few_shot_template=FewShotPromptTemplate(
    example_prompt=prompt_template,#模板
    examples=examples_data,#填充的内容
    prefix="下面是一些有关单词翻译成实例",
    suffix="基于前面的示例告知我，{input_word}的反义词是？",  # 示例之后的提示词
    input_variables=['input_word'],
)
prompt_txt=few_shot_template.invoke(input={"input_word":"左"}).to_string()
#print(prompt_txt)
model=Tongyi(model="qwen-max")
print(model.invoke(input=prompt_txt))