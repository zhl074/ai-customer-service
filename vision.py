"""图片理解：调用视觉模型分析用户上传的图片"""

from __future__ import annotations

import base64
import logging
import re

import config

logger = logging.getLogger(__name__)

_vision_client = None


def _get_client():
    global _vision_client
    if _vision_client is None:
        from openai import OpenAI

        _vision_client = OpenAI(
            api_key=config.API_KEY,
            base_url=config.LLM_BASE_URL,
            timeout=config.VISION_TIMEOUT,
        )
    return _vision_client


_DATA_URL_RE = re.compile(r"^data:image/(png|jpe?g|webp|gif|bmp);base64,", re.IGNORECASE)


def validate_data_url(data_url: str) -> str:
    """
    校验并返回规范化后的 data URL。
    data URL 形如：data:image/png;base64,iVBORw0KGgo...
    """
    if not isinstance(data_url, str) or not data_url:
        raise ValueError("图片数据为空")

    if not _DATA_URL_RE.match(data_url):
        raise ValueError("图片格式不支持，请上传 png / jpg / webp / gif / bmp")

    # 粗略限制体积：base64 长度 * 3/4 ≈ 原始字节数
    approx_bytes = len(data_url) * 3 // 4
    if approx_bytes > config.MAX_IMAGE_MB * 1024 * 1024:
        raise ValueError(f"图片过大（约 {approx_bytes / 1024 / 1024:.1f} MB），"
                         f"请压缩到 {config.MAX_IMAGE_MB} MB 以内")

    # 确认 base64 部分能解码（提前报错，避免把坏数据发给模型）
    payload = data_url.split(",", 1)[1]
    try:
        base64.b64decode(payload, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("图片数据损坏，无法解析") from exc

    return data_url


def analyze_image(data_url: str) -> str:
    """
    让视觉模型分析图片，返回中文描述。

    描述会用于两件事：
      1. 展示给用户（前端显示"图片识别结果"）
      2. 作为检索 query 的一部分，去知识库找对应政策

    失败时抛异常，由调用方决定降级策略。
    """
    data_url = validate_data_url(data_url)

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": config.VISION_PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    }]

    last_err: Exception | None = None
    # 主模型额度不足时自动降级到备用模型
    for model in (config.VISION_MODEL, config.VISION_FALLBACK_MODEL):
        if not model:
            continue
        try:
            resp = _get_client().chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=config.VISION_MAX_TOKENS,
                temperature=0.2,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text:
                logger.info("图片分析完成（%s），%d 字", model, len(text))
                return text
            last_err = RuntimeError("视觉模型返回空内容")
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning("视觉模型 %s 调用失败: %s", model, e)

    raise RuntimeError(f"图片分析失败：{last_err}")