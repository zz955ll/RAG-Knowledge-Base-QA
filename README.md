\# 🤖 RAG 知识库问答系统



基于 RAG（Retrieval-Augmented Generation）架构的智能知识库问答系统。支持上传多种格式文档，通过关键词检索或向量检索找到相关内容，再调用大模型 API 生成智能答案。



\[!\[Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)]()



\## ✨ 功能特点



\- 📄 \*\*多格式支持\*\*：TXT、PDF、Word、Excel、CSV

\- 🔍 \*\*智能检索\*\*：支持关键词检索和向量语义检索

\- 💬 \*\*多轮对话\*\*：记住上下文，支持连续问答

\- 🤖 \*\*大模型集成\*\*：接入通义千问 API，生成智能答案

\- 🛡️ \*\*兜底逻辑\*\*：知识库没有时直接问大模型

\- 🎨 \*\*Web 界面\*\*：基于 Streamlit 的现代化界面



\## 📸 截图



!\[主界面](screenshots/main.png)



\## 🚀 快速开始



\### 安装依赖



```bash

pip install -r requirements.txt

