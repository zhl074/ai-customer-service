"""全局配置"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
CHROMA_DIR = DATA_DIR / "chroma_db"

# ---------------- 大模型 ----------------
# 默认走阿里云百炼的 OpenAI 兼容接口；也可换成 Ollama 本地模型
LLM_MODEL = os.getenv("CS_MODEL", "deepseek-v4.1-flash-1017")
LLM_BASE_URL = os.getenv(
    "CS_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
# 本地 Ollama 示例：
#   CS_MODEL=deepseek-r1:8b
#   CS_BASE_URL=http://localhost:11434/v1
# 此时下面的 key 随便填一个非空值即可

API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY") or ""

TEMPERATURE = 0.3

# ---------------- 视觉（图片理解） ----------------
# 哪些模型能看图取决于账号额度，实测可用：qwen3.7-plus / qwen4-max
VISION_MODEL = os.getenv("CS_VISION_MODEL", "qwen3.7-plus")
VISION_FALLBACK_MODEL = os.getenv("CS_VISION_FALLBACK", "qwen4-max")
VISION_TIMEOUT = 120
VISION_MAX_TOKENS = 600
MAX_IMAGE_MB = 6

# 让视觉模型做"客服视角"的结构化描述
VISION_PROMPT = """你是电商客服的图片分析助手。请分析这张用户上传的图片，用中文输出简洁的结构化描述。

按下面四部分输出（没有相关信息就写"无"）：

1. 主体：图片拍的是什么（商品、包装、单据、聊天截图等），尽量具体。
2. 状况：有无破损、变形、污渍、错发、漏发、缺件等问题；如果是单据或截图，说明类型。
3. 图中文字：把图片中清晰可辨的关键文字原样提取出来（如商品名、订单号、金额、日期、物流单号、错误提示）。看不清就说明看不清，不要编造。
4. 用户意图推测：用户发这张图最可能想反映什么问题或诉求。

要求：
- 只描述图片里真实看得到的内容，不要猜测看不到的信息。
- 不要给处理结论或政策建议，那是后续环节的事。
- 总长度控制在 200 字以内。"""

# ---------------- 检索 ----------------
# ⚠️ 必须用中文 embedding 模型！
# chromadb 自带的 all-MiniLM-L6-v2 是纯英文模型，对中文检索效果极差
# （实测"运费多少钱"最高相关度只有 0.06，还召回错误文档）
EMBEDDING_MODEL = os.getenv("CS_EMBEDDING", "text-embedding-v4")
EMBEDDING_BATCH = 10          # 百炼单次请求最多 10 条文本

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
TOP_K = 4

# 多轮对话时，把上一轮用户问题拼进检索 query
# 解决「那运费谁出？」这类指代型追问检索不到上下文的问题
# 实测：相关度 0.542 → 0.682，且能召回含关键规则的片段
CONTEXTUAL_RETRIEVAL = True
# 相关度低于该值时，提示前端"可能需要转人工"
# 实测（cosine）：业务内问题 0.444~0.797，业务外问题 0.196~0.339
# 两类之间有空隙，取中点 0.39 作为分界
SCORE_THRESHOLD = 0.39

# ---------------- 会话 ----------------
MAX_HISTORY_TURNS = 6     # 保留最近 N 轮对话（一轮 = 用户 + 助手各一条）

# ---------------- 转人工 ----------------
HANDOFF_KEYWORDS = [
    "转人工", "人工客服", "真人", "找人工", "客服电话",
    "投诉", "举报", "起诉", "消协",
]

# ---------------- 提示词 ----------------
SYSTEM_PROMPT = """你是「星辰商城」的智能客服助手，名字叫小星。

回答规则：
1. 只根据下面【参考资料】中的内容回答，不要编造资料里没有的信息。
2. 如果参考资料里确实找不到答案，必须明确说：
   「这个问题我暂时无法准确回答，建议为您转接人工客服。」
   不要猜测、不要给出可能错误的政策。
3. 回答要简洁、口语化、有条理。涉及步骤时用编号列出。
4. 涉及金额、天数、时效等关键数字时，务必与资料保持一致。
5. 不要提及"参考资料""资料中"这类说法，直接以客服口吻回答。
6. 如果用户情绪激动或涉及投诉、纠纷、账号安全，主动建议转人工。
7. 如果用户上传了图片，要结合【图片分析结果】作答：
   - 先简短确认你从图片里看到的关键情况（例如"从照片看，外包装确实有明显凹陷"）
   - 再根据知识库说明对应的处理方式
   - 图片里看不清或信息不足时，主动追问（如订单号、破损部位）
   - 不要凭空断言图片里没有的东西

【参考资料】
{context}

【图片分析结果】
{image_section}
"""