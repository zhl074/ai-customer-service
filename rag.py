"""RAG 引擎：知识库加载、切分、向量化、检索"""

from __future__ import annotations

import logging
from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

logger = logging.getLogger(__name__)

_vectorstore: Chroma | None = None
_embeddings: OpenAIEmbeddings | None = None


def get_embeddings() -> OpenAIEmbeddings:
    """
    中文 embedding 模型（百炼 text-embedding-v4，1024 维）。

    注意 check_embedding_ctx_length=False：
    OpenAIEmbeddings 默认会用 tiktoken 先分词、再分批，这对非 OpenAI 模型
    容易报错或截断。关掉后直接把原文发给接口，行为更可控。
    """
    global _embeddings
    if _embeddings is None:
        if not config.API_KEY:
            raise RuntimeError("缺少 API Key，无法初始化 embedding 模型")
        _embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            base_url=config.LLM_BASE_URL,
            api_key=config.API_KEY,
            check_embedding_ctx_length=False,
            chunk_size=config.EMBEDDING_BATCH,
        )
        logger.info("embedding 模型: %s", config.EMBEDDING_MODEL)
    return _embeddings


def load_documents() -> List[Document]:
    """读取 knowledge 目录下所有 .md / .txt 文件"""
    docs: List[Document] = []
    if not config.KNOWLEDGE_DIR.exists():
        logger.warning("知识库目录不存在: %s", config.KNOWLEDGE_DIR)
        return docs

    for path in sorted(config.KNOWLEDGE_DIR.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        # 按文件加载，metadata 带上来源，便于前端展示引用
        docs.append(
            Document(
                page_content=text,
                metadata={"source": path.stem, "file": path.name},
            )
        )
    logger.info("读取到 %d 个知识文件", len(docs))
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """切分成适合检索的小块"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", "。", "，", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # 给每块编号，方便排查
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    logger.info("切分为 %d 个片段", len(chunks))
    return chunks


def build_vectorstore(force_rebuild: bool = False) -> Chroma:
    """
    构建或加载向量库。
    force_rebuild=True 时会清空旧库重新灌入（改了知识库后用）。
    """
    global _vectorstore

    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    if force_rebuild and config.CHROMA_DIR.exists():
        import shutil

        shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("已清空旧向量库")

    docs = load_documents()
    chunks = split_documents(docs)

    # 已经是持久化目录：有数据就直接复用，没有就灌入
    # 显式指定 cosine 距离，保证相关度 = 1 - 余弦距离，语义固定
    store = Chroma(
        collection_name="customer_service",
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    existing = store._collection.count()
    if existing == 0:
        if not chunks:
            raise RuntimeError(
                f"知识库为空，请先把文档放到 {config.KNOWLEDGE_DIR}"
            )
        logger.info("向量库为空，开始灌入 %d 个片段…", len(chunks))
        store.add_documents(chunks)
        logger.info("灌入完成，当前片段数: %d", store._collection.count())
    else:
        logger.info("复用已有向量库，片段数: %d", existing)

    _vectorstore = store
    return store


def get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = build_vectorstore()
    return _vectorstore


def retrieve(question: str) -> Tuple[List[Document], float]:
    """
    检索相关片段。
    返回 (片段列表, 最高相关度得分)。

    用 similarity_search_with_score 拿原始余弦距离，自己算相关度：
        相关度 = 1 - 余弦距离      （范围 -1 ~ 1，越高越相关）
    这样避免 similarity_search_with_relevance_scores 在出现负值时刷一堆
    "Relevance scores must be between 0 and 1" 的警告。
    """
    store = get_vectorstore()
    results = store.similarity_search_with_score(question, k=config.TOP_K)
    if not results:
        return [], 0.0

    docs = [doc for doc, _dist in results]
    # cosine 距离 = 1 - cos_sim，所以 cos_sim = 1 - 距离
    scores = [1.0 - float(dist) for _doc, dist in results]
    best = max(scores)
    return docs, float(best)


def format_context(docs: List[Document]) -> str:
    """把检索到的片段拼成提示词里的参考资料"""
    if not docs:
        return "（无相关资料）"
    parts = []
    for i, d in enumerate(docs, 1):
        source = d.metadata.get("source", "未知")
        parts.append(f"[{i}] （来源：{source}）\n{d.page_content}")
    return "\n\n".join(parts)


def list_sources(docs: List[Document]) -> List[str]:
    """去重后的来源文件名，给前端展示引用"""
    seen = []
    for d in docs:
        s = d.metadata.get("source", "未知")
        if s not in seen:
            seen.append(s)
    return seen


if __name__ == "__main__":
    # 单独运行本文件即可重建向量库
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = build_vectorstore(force_rebuild=True)
    print("\n向量库片段总数:", store._collection.count())
    print("\n--- 检索测试 ---")
    for q in ["退货要几天", "运费多少钱", "怎么开发票"]:
        docs, score = retrieve(q)
        print(f"\n问题: {q}  (最高相关度 {score:.3f})")
        for d in docs[:2]:
            print(f"  · [{d.metadata['source']}] {d.page_content[:60]}…")