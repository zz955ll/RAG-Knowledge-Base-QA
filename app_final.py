# app_final.py - RAG + 兜底逻辑（知识库找不到时直接问大模型）

import os
import streamlit as st
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import jieba
from collections import defaultdict
from dotenv import load_dotenv
import dashscope
from dashscope import Generation

# 加载环境变量
load_dotenv()

# 配置页面
st.set_page_config(page_title="智能知识库问答", page_icon="🤖")
st.title("🤖 智能知识库问答系统")
st.caption("先查知识库，找不到时直接问大模型")

os.makedirs("knowledge_base", exist_ok=True)

# 初始化 DashScope
api_key = os.getenv("DASHSCOPE_API_KEY")
has_api = api_key is not None and api_key != ""

if has_api:
    dashscope.api_key = api_key

def load_all_documents(directory_path):
    """加载目录下所有文档"""
    documents = []
    supported_ext = ['.txt', '.pdf']
    
    for filename in os.listdir(directory_path):
        file_ext = os.path.splitext(filename)[1].lower()
        file_path = os.path.join(directory_path, filename)
        
        try:
            if file_ext == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
                docs = loader.load()
                documents.extend(docs)
                st.write(f"✅ 已加载：{filename}")
            elif file_ext == '.pdf':
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                documents.extend(docs)
                st.write(f"✅ 已加载：{filename}")
        except Exception as e:
            st.error(f"加载 {filename} 失败：{e}")
    
    return documents

def build_keyword_index(chunks):
    """构建关键词索引"""
    keyword_index = defaultdict(list)
    
    for i, chunk in enumerate(chunks):
        words = jieba.cut(chunk.page_content)
        for word in words:
            word = word.strip()
            if len(word) >= 2:
                keyword_index[word].append(i)
    
    return keyword_index

def search(query, keyword_index, chunks):
    """搜索相关文档"""
    words = [w.strip() for w in jieba.cut(query) if len(w.strip()) >= 2]
    
    scores = defaultdict(int)
    for word in words:
        for idx in keyword_index.get(word, []):
            scores[idx] += 1
    
    if not scores:
        return []
    
    sorted_idx = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    results = [chunks[i] for i in sorted_idx[:3]]
    return results

def generate_answer(query, contexts=None):
    """使用大模型生成答案"""
    if not has_api:
        return "请配置 DASHSCOPE_API_KEY"
    
    if contexts and len(contexts) > 0:
        context_text = "\n\n---\n\n".join([doc.page_content for doc in contexts])
        prompt = f"""请根据以下参考资料回答问题。

【参考资料】
{context_text}

【问题】
{query}

要求：只基于参考资料回答，不要编造。回答简洁准确。
"""
    else:
        prompt = f"""请直接回答用户的问题。

【问题】
{query}

要求：回答简洁准确有帮助。
"""
    
    try:
        response = Generation.call(
            model='qwen-turbo',
            prompt=prompt,
            max_tokens=500,
            temperature=0.3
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
    
    files = os.listdir("knowledge_base") if os.path.exists("knowledge_base") else []
    if files:
        st.write(f"📄 共 {len(files)} 份文档：")
        for f in files:
            st.write(f"  - {f}")
    else:
        st.write("暂无文档")
    
    st.divider()
    
    if st.button("🔄 构建知识库", use_container_width=True):
        with st.spinner("构建中..."):
            docs = load_all_documents("knowledge_base")
            if docs:
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                chunks = text_splitter.split_documents(docs)
                keyword_index = build_keyword_index(chunks)
                st.session_state['keyword_index'] = keyword_index
                st.session_state['chunks'] = chunks
                st.success(f"构建成功！共 {len(chunks)} 个片段")
            else:
                st.error("请在 knowledge_base 放入文档")
    
    st.divider()
    
    st.header("🔧 系统状态")
    if has_api:
        st.success("✅ 大模型已连接")
    else:
        st.warning("⚠️ 未配置 API Key")
    
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state['messages'] = []
        st.rerun()

# 主界面
st.header("💬 智能问答")

if 'messages' not in st.session_state:
    st.session_state['messages'] = []

if 'keyword_index' not in st.session_state:
    st.info("👈 请先在左侧点击「构建知识库」")
else:
    # 显示对话历史
    for msg in st.session_state['messages']:
        with st.chat_message(msg['role']):
            st.write(msg['content'])
    
    # 输入框
    if prompt := st.chat_input("请输入您的问题..."):
        st.session_state['messages'].append({'role': 'user', 'content': prompt})
        with st.chat_message('user'):
            st.write(prompt)
        
        with st.chat_message('assistant'):
            with st.spinner("思考中..."):
                # 检索
                results = search(prompt, st.session_state['keyword_index'], st.session_state['chunks'])
                
                if results:
                    st.info("📚 基于知识库回答")
                    with st.expander("📖 查看参考资料"):
                        for i, doc in enumerate(results):
                            st.write(f"**来源 {i+1}:**")
                            st.write(doc.page_content)
                            st.write("---")
                else:
                    st.info("🌐 直接问大模型")
                
                answer = generate_answer(prompt, results if results else None)
                st.write(answer)
        
        st.session_state['messages'].append({'role': 'assistant', 'content': answer})
        st.rerun()