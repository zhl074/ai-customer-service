"""AI 智能客服系统 —— FastAPI 主服务"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import config
import rag
import session as session_mod
import vision

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
# 压掉 httpx 每次请求都打印的 INFO 日志，保持控制台干净
for noisy in ("httpx2", "httpx", "httpcore2", "openai"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("customer-service")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

_llm = None


def get_llm():
    """懒加载大模型客户端"""
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI

        if not config.API_KEY:
            raise RuntimeError(
                "缺少 API Key：请先设置环境变量 DASHSCOPE_API_KEY 或 OPENAI_API_KEY"
            )
        _llm = ChatOpenAI(
            model=config.LLM_MODEL,
            base_url=config.LLM_BASE_URL,
            api_key=config.API_KEY,
            temperature=config.TEMPERATURE,
            streaming=True,
        )
        logger.info("大模型已就绪: %s @ %s", config.LLM_MODEL, config.LLM_BASE_URL)
    return _llm


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("正在加载知识库…")
    try:
        await asyncio.to_thread(rag.build_vectorstore)
        logger.info("知识库加载完成")
    except Exception as e:  # noqa: BLE001
        logger.error("知识库加载失败: %s", e)
    yield
    logger.info("服务关闭")


app = FastAPI(title="星辰商城 · AI 智能客服", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------- 数据模型
class ChatRequest(BaseModel):
    # 允许只发图片不发文字，所以 message 可以是空串
    message: str = Field(default="", max_length=2000)
    session_id: str | None = None
    # 图片以 data URL 形式传入：data:image/png;base64,xxxx
    image: str | None = None


class HandoffRequest(BaseModel):
    session_id: str
    reason: str = "用户点击转人工"


# ---------------------------------------------------------------- SSE 工具
def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------- 路由
@app.get("/")
async def index():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(404, "前端页面缺失")
    return FileResponse(page)


@app.get("/api/health")
async def health():
    try:
        store = rag.get_vectorstore()
        chunks = store._collection.count()
        kb_ok = chunks > 0
    except Exception as e:  # noqa: BLE001
        chunks = 0
        kb_ok = False
        logger.warning("健康检查：知识库异常 %s", e)

    return {
        "status": "ok" if kb_ok and config.API_KEY else "degraded",
        "model": config.LLM_MODEL,
        "base_url": config.LLM_BASE_URL,
        "api_key_set": bool(config.API_KEY),
        "knowledge_chunks": chunks,
        **session_mod.store.stats(),
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """流式对话（SSE）"""
    sess = session_mod.store.get_or_create(req.session_id)
    user_text = req.message.strip()

    if not user_text and not req.image:
        raise HTTPException(400, "消息不能为空：请提供文字或图片")

    async def event_stream() -> AsyncGenerator[str, None]:
        # 1) 会话信息
        yield sse({"type": "session", "session_id": sess.session_id})

        # 2) 图片分析（有图才做）
        image_desc = ""
        if req.image:
            yield sse({"type": "stage", "text": "正在识别图片…"})
            try:
                image_desc = await asyncio.to_thread(vision.analyze_image, req.image)
                yield sse({"type": "vision", "text": image_desc})
            except Exception as e:  # noqa: BLE001
                logger.warning("图片分析失败: %s", e)
                yield sse({"type": "vision_error", "message": str(e)})
                # 图片失败但用户有文字：继续按文字流程处理
                if not user_text:
                    yield sse({
                        "type": "error",
                        "message": "图片识别失败，请换一张图片重试，或者直接用文字描述问题",
                    })
                    return

        # 3) 命中转人工关键词 —— 直接转，不走模型
        reason = session_mod.needs_handoff(user_text)
        if reason:
            ticket = session_mod.store.mark_handoff(sess, reason)
            sess.add("user", user_text)
            reply = (
                "好的，正在为您转接人工客服，请稍候。\n"
                f"您的工单号是 {ticket['ticket_id']}，"
                "人工客服会在工作时间内与您联系。"
            )
            sess.add("assistant", reply)
            yield sse({"type": "token", "text": reply})
            yield sse({
                "type": "meta",
                "handoff": True,
                "ticket": ticket,
                "sources": [],
                "score": 0.0,
            })
            yield sse({"type": "done"})
            return

        # 4) 取历史（检索和生成都要用，先算出来）
        history = sess.history(config.MAX_HISTORY_TURNS)

        # 5) 检索知识库
        #    检索 query 由三部分拼成：上一轮用户问题 + 本轮文字 + 图片分析结果
        #    · 拼接上一轮：解决「那运费谁出？」这类指代型追问
        #    · 拼接图片描述：用户只发图时也能检索到对应政策
        q_parts: list[str] = []
        if config.CONTEXTUAL_RETRIEVAL:
            prev_user = next(
                (m["content"] for m in reversed(history) if m["role"] == "user"),
                None,
            )
            if prev_user:
                q_parts.append(prev_user)
        if user_text:
            q_parts.append(user_text)
        if image_desc:
            q_parts.append(image_desc)
        retrieval_query = "\n".join(q_parts) or user_text

        try:
            docs, best_score = await asyncio.to_thread(rag.retrieve, retrieval_query)
        except Exception as e:  # noqa: BLE001
            logger.exception("检索失败")
            yield sse({"type": "error", "message": f"知识库检索失败: {e}"})
            return

        context = rag.format_context(docs)
        sources = rag.list_sources(docs)

        # 6) 组装消息：system(内含资料 + 图片分析结果) + 历史 + 本次提问
        image_section = image_desc or "（本轮用户没有上传图片）"
        messages = [{
            "role": "system",
            "content": config.SYSTEM_PROMPT.format(
                context=context, image_section=image_section
            ),
        }]
        messages.extend(history)
        user_content = user_text or "（用户只发了图片，没有附文字）"
        messages.append({"role": "user", "content": user_content})

        # 7) 流式生成
        answer_parts: list[str] = []
        try:
            llm = get_llm()
            async for chunk in llm.astream(messages):
                piece = chunk.content
                if piece:
                    answer_parts.append(piece)
                    yield sse({"type": "token", "text": piece})
        except Exception as e:  # noqa: BLE001
            logger.exception("模型调用失败")
            yield sse({"type": "error", "message": f"模型调用失败: {e}"})
            return

        answer = "".join(answer_parts)

        # 8) 保存到会话
        #    把图片描述一起存进去，后续追问才能延续"刚才那张图"的上下文
        stored_user = user_text
        if image_desc:
            stored_user = f"{user_text}\n[图片内容：{image_desc}]".strip()
        sess.add("user", stored_user or "[用户发送了一张图片]")
        sess.add("assistant", answer)

        # 9) 判断是否该建议转人工
        low_confidence = best_score < config.SCORE_THRESHOLD
        says_handoff = "转接人工" in answer or "转人工" in answer
        suggest = low_confidence or says_handoff

        yield sse({
            "type": "meta",
            "handoff": False,
            "handoff_suggested": suggest,
            "sources": sources,
            "score": round(best_score, 3),
            "low_confidence": low_confidence,
            "has_image": bool(image_desc),
        })
        yield sse({"type": "done"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/handoff")
async def handoff(req: HandoffRequest):
    """用户主动点击转人工"""
    sess = session_mod.store.get_or_create(req.session_id)
    if sess.handoff:
        return {"ok": True, "message": "已在人工队列中", "session": sess.to_dict()}
    ticket = session_mod.store.mark_handoff(sess, req.reason)
    return {"ok": True, "ticket": ticket, "session": sess.to_dict()}


@app.post("/api/reset")
async def reset(req: HandoffRequest):
    ok = session_mod.store.reset(req.session_id)
    return {"ok": ok, "new_session": session_mod.store.create().session_id}


@app.get("/api/tickets")
async def tickets():
    """人工客服侧查看待处理工单"""
    return {"tickets": session_mod.store.tickets()}


@app.post("/api/kb/reload")
async def reload_kb():
    """知识库改动后重建向量库"""
    try:
        store = await asyncio.to_thread(rag.build_vectorstore, True)
        return {"ok": True, "chunks": store._collection.count()}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"重建失败: {e}") from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)