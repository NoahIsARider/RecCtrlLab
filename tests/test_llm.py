from __future__ import annotations

import json

from llm.parser import RuleParser, evaluate, make_parser
from llm.schema import parse_ttl


def test_rule_parser_basic():
    p = RuleParser()
    d = p.parse("别推美妆了", user_id="u", version="delta-0001")
    assert [(o.field, o.value, o.op) for o in d.ops] == [("category", "美妆", "down")]
    assert 0.0 <= d.ops[0].strength <= 1.0


def test_parser_emits_nothing_for_unactionable_text():
    d = RuleParser().parse("how does the recommender work", user_id="u", version="delta-0001")
    assert d.ops == []


def test_ttl_parsing():
    assert parse_ttl("7d") == 7 * 86400
    assert parse_ttl("12h") == 12 * 3600


def test_eval_set_quality_floor():
    q = evaluate(make_parser("rule"), "llm/eval_set.jsonl")
    assert q["n"] >= 30
    # the rule lexicon is cheap; anything below this means a regression, not a language problem
    assert q["exact_match"] >= 0.85
    assert q["op_precision"] >= 0.95


def test_delta_payload_is_json_serialisable():
    d = RuleParser().parse("想看无糖食谱", user_id="u", version="delta-0002")
    payload = json.loads(json.dumps(d.as_dict(), ensure_ascii=False))
    assert payload["ops"][0]["field"] in {"category", "tag"}
