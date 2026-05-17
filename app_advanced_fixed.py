# app_advanced_fixed.py - 向量检索 + 对话历史 + 多文件格式（修复版）

import os
import streamlit as st
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader,
    CSVLoader, UnstructuredExcelLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import dashscope
from dashscope import Generation
import numpy as np

# 加载环境变量
load_dotenv()

# 配置页面
st.set_page_config(page_title="智能知识库问答", page_icon="🤖", layout="wide")
st.title("🤖 智能知识库问答系统")
st.caption("支持 PDF/Word/Excel/TXT | 向量检索 | 多轮对话")

os.makedirs("knowledge_base", exist_ok=True)

# 初始化大模型
api_key = os.getenv("DASHSCOPE_API_KEY")
has_api = api_key is not None and api_key != ""
if has_api:
    dashscope.api_key = api_key


# 自定义嵌入类（使用 sentence_transformers）
class SentenceTransformerEmbeddings:
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()


# 初始化嵌入模型
@st.cache_resource
def get_embeddings():
    return SentenceTransformerEmbeddings()


def load_document(file_path):
    """根据文件类型加载文档"""
    file_ext = os.path.splitext(file_path)[1].lower()

    try:
        if file_ext == '.txt':
            loader = TextLoader(file_path, encoding='utf-8')
        elif file_ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif file_ext == '.docx':
            loader = UnstructuredWordDocumentLoader(file_path)
        elif file_ext == '.csv':
            loader = CSVLoader(file_path, encoding='utf-8')
        elif file_ext in ['.xlsx', '.xls']:
            loader = UnstructuredExcelLoader(file_path, mode="elements")
        else:
            return None

        return loader.load()
    except Exception as e:
        st.error(f"加载失败 {file_path}: {e}")
        return None


def load_all_documents(directory_path):
    """加载目录下所有文档"""
    documents = []
    supported_ext = ['.txt', '.pdf', '.docx', '.csv', '.xlsx', '.xls']

    for filename in os.listdir(directory_path):
        file_ext = os.path.splitext(filename)[1].lower()
        if file_ext in supported_ext:
            file_path = os.path.join(directory_path, filename)
            docs = load_document(file_path)
            if docs:
                documents.extend(docs)
                st.write(f"✅ 已加载：{filename}")

    return documents


def build_vector_store(documents):
    """构建向量数据库"""
    if not documents:
        return None

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    st.write(f"📊 文档已切分为 {len(chunks)} 个片段")

    embeddings = get_embeddings()
    vectordb = FAISS.from_documents(chunks, embeddings)
    vectordb.save_local("./faiss_vector_index")

    return vectordb


def load_vector_store():
    """加载已有向量数据库"""
    if not os.path.exists("./faiss_vector_index"):
        return None
    embeddings = get_embeddings()
    return FAISS.load_local("./faiss_vector_index", embeddings, allow_dangerous_deserialization=True)


def search_semantic(query, vectordb, k=3):
    """语义搜索"""
    if not vectordb:
        return []
    return vectordb.similarity_search(query, k=k)


def generate_answer(query, contexts, chat_history=None):
    """生成答案（支持对话历史）"""
    if not has_api:
        return "请配置 DASHSCOPE_API_KEY"

    # 构建上下文
    if contexts:
        context_text = "\n\n---\n\n".join([doc.page_content for doc in contexts])
        prompt_mode = "knowledge"
    else:
        context_text = ""
        prompt_mode = "direct"

    # 构建对话历史字符串
    history_text = ""
    if chat_history:
        history_list = []
        for h in chat_history[-3:]:
            if h.get('user') and h.get('assistant'):
                history_list.append(f"用户：{h['user']}\n助手：{h['assistant']}")
        if history_list:
            history_text = "\n\n".join(history_list)
            history_text = f"\n\n【对话历史】\n{history_text}\n"

    if prompt_mode == "knowledge":
        prompt = f"""你是一个专业的知识库问答助手。请根据以下参考资料回答问题。

【参考资料】
{context_text}
{history_text}
【用户问题】
{query}

【要求】
1. 只基于参考资料回答，不要编造信息
2. 回答要简洁、准确
3. 如果可能，注明信息来源

【回答】
"""
    else:
        prompt = f"""你是一个智能助手。请直接回答用户的问题。
{history_text}
【用户问题】
{query}

【要求】
1. 回答要简洁、准确、有帮助
2. 如果问题超出常识范围，请诚实说明

【回答】
"""

    try:
        response = Generation.call(
            model='qwen-turbo',
            prompt=prompt,
            max_tokens=500,
            temperature=0.3,
            top_p=0.9
        )

        if response.status_code == 200:
            return response.output.text
        else:
            return f"API 调用失败：{response.message}"
    except Exception as e:
        return f"出错：{str(e)}"


# 侧边栏
with st.sidebar:
    st.header("📁 知识库管理")

    # 显示当前文档
    if os.path.exists("knowledge_base"):
        files = os.listdir("knowledge_base")
        if files:
            st.write(f"📄 共 {len(files)} 份文档：")
            for f in files:
                st.write(f"  - {f}")
        else:
            st.write("暂无文档")

    st.divider()

    # 上传文件
    st.subheader("📤 上传文档")
    uploaded_files = st.file_uploader(
        "支持 TXT, PDF, Word, Excel, CSV",
        type=['txt', 'pdf', 'docx', 'xlsx', 'xls', 'csv'],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_path = os.path.join("knowledge_base", uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"已上传：{uploaded_file.name}")

        # 上传后自动重建
        with st.spinner("正在重建知识库..."):
            docs = load_all_documents("knowledge_base")
            if docs:
                vectordb = build_vector_store(docs)
                st.session_state['vectordb'] = vectordb
                st.success("知识库已更新！")
            st.rerun()

    st.divider()

    # 构建按钮
    if st.button("🔄 重建知识库", use_container_width=True):
        with st.spinner("正在构建..."):
            docs = load_all_documents("knowledge_base")
            if docs:
                vectordb = build_vector_store(docs)
                st.session_state['vectordb'] = vectordb
                st.success(f"构建成功！")
            else:
                st.warning("请在 knowledge_base 文件夹中放入文档")

    st.divider()

    # 系统状态
    st.header("🔧 系统状态")
    if has_api:
        st.success("✅ 大模型已连接")
    else:
        st.warning("⚠️ 未配置 API Key")

    if 'vectordb' in st.session_state:
        st.success("✅ 向量知识库已加载")

    # 清空对话按钮
    if st.button("🗑️ 清空对话历史", use_container_width=True):
        st.session_state['messages'] = []
        st.rerun()

# 主界面 - 对话历史
st.header("💬 智能问答")

# 初始化对话历史
if 'messages' not in st.session_state:
    st.session_state['messages'] = []

# 加载已有向量数据库
if 'vectordb' not in st.session_state:
    vectordb = load_vector_store()
    if vectordb:
        st.session_state['vectordb'] = vectordb

# 显示对话历史
for msg in st.session_state['messages']:
    with st.chat_message(msg['role']):
        st.write(msg['content'])
        if 'sources' in msg and msg['sources']:
            with st.expander("📖 查看来源"):
                for i, src in enumerate(msg['sources']):
                    st.write(f"**来源 {i + 1}:** {src[:200]}...")

# 输入框
if prompt := st.chat_input("请输入您的问题..."):
    # 添加用户消息
    st.session_state['messages'].append({'role': 'user', 'content': prompt})
    with st.chat_message('user'):
        st.write(prompt)

    # 生成回答
    with st.chat_message('assistant'):
        with st.spinner("思考中..."):
            # 检索
            results = []
            sources = []
            if 'vectordb' in st.session_state:
                results = search_semantic(prompt, st.session_state['vectordb'], k=3)
                sources = [doc.page_content for doc in results]

            # 构建对话历史（用于上下文）
            chat_history = []
            for msg in st.session_state['messages'][-6:-1]:
                if msg['role'] == 'user':
                    chat_history.append({'user': msg['content'], 'assistant': ''})
                elif msg['role'] == 'assistant' and chat_history:
                    chat_history[-1]['assistant'] = msg['content']

            # 生成答案
            answer = generate_answer(prompt, results, chat_history)

            # 添加模式提示
            if results:
                st.info("📚 基于知识库回答")
            else:
                st.info("🌐 直接问大模型")

            st.write(answer)

            if sources:
                with st.expander("📖 查看参考来源"):
                    for i, src in enumerate(sources):
                        st.write(f"**来源 {i + 1}:**")
                        st.write(src)
                        st.write("---")

    # 保存助手消息
    st.session_state['messages'].append({
        'role': 'assistant',
        'content': answer,
        'sources': sources
    })