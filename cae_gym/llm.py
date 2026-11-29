"""LLM 策略与 API 调用封装（自 scripts/run_frontier_zeroshot.py 迁入共用）。

端点须为 OpenAI 兼容的 chat/completions 接口：默认智谱开放平台，可用环境变量
CAE_LLM_API_URL 换成任何兼容端点；密钥读 ZHIPU_API_KEY。
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request

API_URL = os.environ.get(
    "CAE_LLM_API_URL", "https://open.bigmodel.cn/api/paas/v4/chat/completions")
FENCE_RE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.DOTALL)

# 直连端点的 opener（不走系统代理）
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api_key() -> str:
    key = os.environ.get("ZHIPU_API_KEY")
    if key:
        return key
    raise RuntimeError("找不到 API key：请设环境变量 ZHIPU_API_KEY")


def call_glm(prompt: str, key: str, *, model: str = "glm-5.3",
             temperature: float = 0.6, max_tokens: int = 16384,
             retries: int = 3, timeout: int = 300) -> dict:
    body = json.dumps({
        "model": model, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    last = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                API_URL, data=body, method="POST",
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"})
            with _OPENER.open(req, timeout=timeout) as resp:
                d = json.loads(resp.read())
            content = d["choices"][0]["message"].get("content") or ""
            if content.strip():
                return d
            last = f"空 content (finish={d['choices'][0].get('finish_reason')})"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"API {retries} 连败: {last}")


def extract_deck(text: str) -> str | None:
    blocks = [b for b in FENCE_RE.findall(text)
              if "*" in b and any(k in b.upper() for k in ("*NODE", "*ELEMENT", "*HEADING"))]
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    # 裸 deck(无围栏,SFT 教师形态)——形态语义版(M4.6 全形态修,spec §8;
    # 前版锚 *END STEP 行尾把教师 `** PROBE` 尾行整体切掉:轨迹源 45/45
    # 切尾、rp1.05 列 20/24,scan_extract_forms 基线实锤)。语义:
    # ①自首个行首 *HEADING 起;②有闭合步=到最后一个 *END STEP 行尾,
    #   其后仅注释(`**`)/空白的尾块保留(PROBE 存活),自首个非注释
    #   行起=尾缀散文整段弃;③无闭合步(截断)吃到串尾(原兜底);
    # ④无 *NODE 视为非 deck。
    m = re.search(r"^\*HEADING\b", text, re.IGNORECASE | re.MULTILINE)
    if not m:
        return None
    deck = text[m.start():]
    end = deck.upper().rfind("*END STEP")
    if end != -1:
        eol = deck.find("\n", end)
        eol = len(deck) if eol == -1 else eol
        head, tail = deck[:eol], deck[eol:]
        keep = []
        for line in tail.splitlines(keepends=True):
            if line.strip() == "" or line.lstrip().startswith("**"):
                keep.append(line)
            else:
                break  # 尾缀散文起点:该行及其后整段弃
        deck = head + "".join(keep)
    if "*NODE" not in deck.upper():
        return None
    return deck.strip() + "\n"



class GlmPolicy:
    """gym 策略：观察(题面或纠错反馈) → deck 文本（内含围栏提取与重试）。"""

    def __init__(self, *, model: str = "glm-5.3", temperature: float = 0.6,
                 max_tokens: int = 16384, key: str | None = None) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.key = key or api_key()
        self.calls = 0
        self.last_response: dict | None = None   # 最近一次 API 原始响应（评测审计用）
        self.usage_total: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    def __call__(self, obs: str) -> str:
        d = call_glm(obs, self.key, model=self.model,
                     temperature=self.temperature, max_tokens=self.max_tokens)
        self.calls += 1
        self.last_response = d
        u = d.get("usage", {})
        self.usage_total["prompt_tokens"] += u.get("prompt_tokens", 0)
        self.usage_total["completion_tokens"] += u.get("completion_tokens", 0)
        deck = extract_deck(d["choices"][0]["message"].get("content") or "")
        if deck is None:
            raise ValueError("响应中未提取到 deck（无合规围栏块）")
        return deck
