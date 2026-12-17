"""Single-turn instruction parser: text -> structured delta.

Two implementations, one contract:
  * `RuleParser`  -- deterministic slot filling over a bilingual trigger lexicon;
  * `QwenParser`  -- local Qwen instruct model with the JSON schema above, retry
                     once on invalid JSON, then fall back to the rule parser.

Explicitly out of scope: multi-turn dialogue, recommendation wording, and any
output that is not a delta. That boundary is the whole point of E4.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from control.delta import DeltaOp, DeltaVersion
from llm.schema import TTL_UNITS, delta_from_payload

DOWN_TRIGGERS = [
    "别推", "不要推", "别再推", "别给我", "不想看", "不想再", "不感兴趣", "没兴趣", "少推", "减少",
    "屏蔽", "拉黑", "腻了", "看腻", "听腻",
    "stop recommending", "stop showing", "no more", "less", "fewer", "mute", "hide", "block",
    "tired of", "not interested",
]
UP_TRIGGERS = [
    "想看", "多推", "多来", "多看", "来点", "推荐", "多点", "增加", "喜欢",
    "show me", "more", "recommend", "interested in", "i like",
]

# Order matters: longest first so "想看无糖食谱" does not match a shorter alias.
CATEGORY_LEXICON = {
    "美妆": ["美妆", "化妆", "彩妆", "护肤", "beauty", "makeup", "skincare"],
    "美食": ["美食", "吃", "食谱", "菜", "food", "recipe", "cooking"],
    "游戏": ["游戏", "手游", "电竞", "game", "gaming"],
    "数码": ["数码", "手机", "电脑", "gadget", "tech", "phone"],
    "体育": ["体育", "健身", "篮球", "足球", "sport", "fitness"],
    "汽车": ["汽车", "车", "car", "auto"],
    "母婴": ["母婴", "育儿", "宝宝", "baby", "parenting"],
    "旅行": ["旅行", "旅游", "travel"],
    "音乐": ["音乐", "歌", "music", "song"],
    "影视": ["影视", "电影", "剧", "movie", "film"],
    "财经": ["财经", "理财", "股票", "finance", "stock"],
    "教育": ["教育", "学习", "课程", "education", "course"],
}

TAG_LEXICON = {
    "无糖": ["无糖", "低糖", "sugar-free", "low sugar"],
    "高蛋白": ["高蛋白", "蛋白", "protein"],
    "入门": ["入门", "新手", "beginner"],
}

TTL_PATTERN = re.compile(r"(\d+)\s*(天|日|周|小时|分钟|d|h|m|w|day|days|week|hour|hours|minute|minutes)", re.I)
TTL_ZH = {"天": "d", "日": "d", "周": "w", "小时": "h", "分钟": "m"}


def _ttl_to_seconds(text: str) -> float:
    m = TTL_PATTERN.search(text)
    if not m:
        return 0.0
    value = int(m.group(1))
    unit = m.group(2).lower()
    unit = TTL_ZH.get(unit, unit)
    if unit == "w":
        return value * 7 * 86400.0
    if unit in {"day", "days"}:
        return value * 86400.0
    if unit in {"hour", "hours"}:
        return value * 3600.0
    if unit in {"minute", "minutes"}:
        return value * 60.0
    return value * TTL_UNITS.get(unit, 86400)


def _strength_for(text: str, default: float) -> float:
    if any(w in text for w in ("非常", "特别", "完全", "彻底", "really", "totally", "completely")):
        return min(1.0, default + 0.2)
    if any(w in text for w in ("一点", "稍微", "有点", "a bit", "slightly")):
        return max(0.1, default - 0.3)
    return default


@dataclass
class RuleParser:
    name: str = "rule"
    # Dataset-native category tokens (e.g. KuaiRand tags, "c03"). When supplied,
    # an exact token match wins over the curated lexicon.
    vocabulary: set[str] | None = None

    def parse(
        self,
        text: str,
        user_id: str,
        version: str,
        ttl_s: float = 604_800.0,
        parsed_at: int = 0,
    ) -> DeltaVersion:
        low = text.strip().lower()
        vocab = sorted({v for v in (self.vocabulary or set()) if v}, key=len, reverse=True)
        ops: list[DeltaOp] = []
        for segment in re.split(r"[，,。.;；!！?？\n]+|\band\b|\bbut\b", low):
            if not segment.strip():
                continue
            if any(t in segment for t in DOWN_TRIGGERS):
                kind = "down"
            elif any(t in segment for t in UP_TRIGGERS):
                kind = "up"
            else:
                continue
            strength = _strength_for(segment, 0.8 if kind == "down" else 0.6)
            hit = next((v for v in vocab if v.lower() in segment), None)
            if hit is not None:
                ops.append(DeltaOp(field="category", value=hit, op=kind, strength=strength))
            else:
                for canonical, aliases in CATEGORY_LEXICON.items():
                    if any(a.lower() in segment for a in aliases):
                        ops.append(DeltaOp(field="category", value=canonical, op=kind, strength=strength))
                        break
            for canonical, aliases in TAG_LEXICON.items():
                if any(a.lower() in segment for a in aliases):
                    ops.append(
                        DeltaOp(
                            field="tag",
                            value=canonical,
                            op="up" if kind == "up" else "down",
                            strength=max(0.3, strength - 0.2),
                        )
                    )
                    break

        ttl = _ttl_to_seconds(low)
        payload = {
            "ops": [
                {"field": o.field, "value": o.value, "op": o.op, "strength": o.strength} for o in ops
            ],
            "ttl": f"{int(ttl or ttl_s)}s",
        }
        # zero ops is a legal answer: "the instruction names nothing I can act on"
        return delta_from_payload(
            payload,
            user_id=user_id,
            version=version,
            source_text=text,
            parsed_at=parsed_at,
            parser=self.name,
            default_ttl_s=ttl_s,
        )


QWEN_PROMPT = """You convert one user instruction into a JSON preference delta.
Allowed fields: category, tag, author, item. Allowed ops: up, down, mute.
strength is a float in [0,1]. ttl is a duration like "7d" or "12h".
Output JSON only, no prose, no markdown. If nothing can be acted on, output {"ops": []}.

Instruction: {text}
JSON:"""


class QwenParser(RuleParser):
    def __init__(self, model_name: str | None = None, fallback: RuleParser | None = None) -> None:
        self.model_name = model_name or os.environ.get("RCL_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.name = f"qwen:{self.model_name}"
        self._fallback = fallback or RuleParser()
        self._model = None
        self._tok = None
        self.available = False
        self._load()

    def _load(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map="auto")
            self.available = True
        except Exception:
            self.available = False

    def parse(self, text, user_id, version, ttl_s=604_800.0, parsed_at=0) -> DeltaVersion:
        if not self.available:
            return self._fallback.parse(text, user_id, version, ttl_s, parsed_at)
        for _ in range(2):
            raw = self._generate(text)
            payload = _extract_json(raw)
            if payload is None:
                continue
            try:
                delta = delta_from_payload(
                    payload,
                    user_id=user_id,
                    version=version,
                    source_text=text,
                    parsed_at=parsed_at,
                    parser=self.name,
                    default_ttl_s=ttl_s,
                )
                return delta
            except Exception:
                continue
        out = self._fallback.parse(text, user_id, version, ttl_s, parsed_at)
        out.parser = f"{self.name}->rule"
        return out

    def _generate(self, text: str) -> str:
        prompt = QWEN_PROMPT.format(text=text)
        ids = self._tok(prompt, return_tensors="pt").to(self._model.device)
        out = self._model.generate(**ids, max_new_tokens=160, do_sample=False)
        return self._tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)


def _extract_json(raw: str) -> dict | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = raw.rstrip("`").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None


def make_parser(kind: str | None = None, vocabulary: set[str] | None = None):
    kind = (kind or os.environ.get("RCL_LLM", "rule")).lower()
    if kind.startswith("qwen"):
        return QwenParser(fallback=RuleParser(vocabulary=vocabulary))
    return RuleParser(vocabulary=vocabulary)


def load_eval_set(path) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate(parser, path) -> dict:
    rows = load_eval_set(path)
    correct = 0
    op_tp = op_fp = op_fn = 0
    for i, row in enumerate(rows):
        out = parser.parse(row["text"], user_id="eval", version=f"delta-{i:04d}")
        want = {(o["field"], o["value"], o["op"]) for o in row["expected"]}
        got = {(o.field, o.value, o.op) for o in out.ops}
        correct += int(want == got)
        op_tp += len(want & got)
        op_fp += len(got - want)
        op_fn += len(want - got)
    return {
        "n": len(rows),
        "exact_match": correct / len(rows) if rows else 0.0,
        "op_precision": op_tp / (op_tp + op_fp) if op_tp + op_fp else 1.0,
        "op_recall": op_tp / (op_tp + op_fn) if op_tp + op_fn else 1.0,
        "parser": getattr(parser, "name", "unknown"),
    }
