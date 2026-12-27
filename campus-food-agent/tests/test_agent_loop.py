"""Agent 流程的測試（作業 2 的迴圈與錯誤處理 + 作業 3 的參數檢查、答案核對）。

這裡用「假的 LLM」（照劇本回答）來測 Agent 的迴圈、錯誤處理、輪數限制和兩個檢查機制。
它測的是我們寫的程式，不是真的 LLM 聰不聰明；真 LLM 的結果見 eval/run_eval.py 和技術文件。
"""
import json

import pytest

from src.agent import (run_agent, format_trace, format_trace_compact, MAX_STEPS_BY_MODE)
from src.answer_check import check_answer, render_answer
from src.llm import LLMError
from src.tools import find_restaurant
from src.validator import check_arguments, sanitize_arguments

GOOD = "如是我聞（蔬食海苔飯捲）有水餃10顆，70 元"
WRONG = json.dumps({"category": "葷食", "keyword": "水餃", "veg": "vegetarian"})
RIGHT = json.dumps({"keyword": "水餃"})


def tool_call(args, name="find_restaurant", call_id="c1"):
    return {"content": "", "tool_calls": [{"id": call_id, "name": name, "arguments": args}]}


def text(content):
    return {"content": content, "tool_calls": []}


def steps(trace):
    """去掉 llm_call（只記計時）後的流程紀錄。"""
    return [t for t in trace if t["type"] != "llm_call"]


class FakeLLM:
    """依序回傳劇本裡的回應；也記下每次收到的 messages。"""
    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(list(messages))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---------- 作業 2：迴圈與錯誤處理（before 模式） ----------

def test_full_flow_tool_then_answer():
    llm = FakeLLM([tool_call(json.dumps({"category": "麵", "veg": "mixed", "max_price": 100})), text("推薦：吉購吉")])
    trace = []
    ans = run_agent("我吃素，朋友吃葷，想吃麵，100元以內", llm, trace, mode="before")
    assert ans == "推薦：吉購吉"
    assert [t["type"] for t in steps(trace)] == ["user_input", "decision", "observation", "final"]
    obs = steps(trace)[2]["result"]
    assert obs["status"] == "ok" and obs["conditions"]["veg"] == "mixed"
    assert llm.seen[1][-1]["role"] == "tool"  # 第二輪 LLM 真的有收到工具結果


def test_no_tool_needed():
    llm = FakeLLM([text("我只能回答校園餐廳推薦")])
    assert "餐廳" in run_agent("今天天氣如何", llm)


def test_bad_json_arguments_do_not_crash():
    llm = FakeLLM([tool_call("{不是json"), text("抱歉查詢出問題")])
    trace = []
    run_agent("想吃麵", llm, trace)
    assert steps(trace)[2]["result"]["status"] == "error"


def test_unknown_tool_and_unknown_parameter():
    llm = FakeLLM([tool_call("{}", name="get_weather"), tool_call('{"cuisine": "麵"}'), text("好")])
    trace = []
    run_agent("x", llm, trace)
    obs = [t["result"]["status"] for t in trace if t["type"] == "observation"]
    assert obs == ["error", "error"]


def test_step_limit_before_mode():
    llm = FakeLLM([tool_call("{}")] * 10)
    trace = []
    ans = run_agent("x", llm, trace, mode="before")
    assert "太久" in ans
    assert sum(t["type"] == "decision" for t in trace) == MAX_STEPS_BY_MODE["before"]


def test_step_limit_after_mode():
    llm = FakeLLM([tool_call("{}")] * 10)
    trace = []
    ans = run_agent("x", llm, trace, mode="after")
    assert "太久" in ans
    assert sum(t["type"] == "decision" for t in trace) == MAX_STEPS_BY_MODE["after"]


def test_llm_server_down():
    assert "連不上 LLM" in run_agent("想吃麵", FakeLLM([LLMError("連不上")]))


def test_missing_data_file_reaches_llm_as_error(monkeypatch, tmp_path):
    monkeypatch.setenv("RESTAURANT_CSV", str(tmp_path / "x.csv"))
    llm = FakeLLM([tool_call('{"category": "麵"}'), text("查詢出了問題，請稍後再試")])
    trace = []
    run_agent("想吃麵", llm, trace)
    assert steps(trace)[2]["result"]["status"] == "error"
    assert json.loads(llm.seen[1][-1]["content"])["status"] == "error"


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        run_agent("x", FakeLLM([]), mode="maybe")


# ---------- 作業 3-1：參數檢查 ----------

def test_before_mode_trusts_wrong_arguments():
    trace = []
    run_agent("我吃葷，想吃水餃", FakeLLM([tool_call(WRONG), text("沒有")]), trace, mode="before")
    assert not any(t["type"] == "validation" for t in trace)
    assert steps(trace)[2]["result"]["conditions"]["veg"] == "vegetarian"


def test_after_mode_asks_llm_to_fix_then_succeeds():
    llm = FakeLLM([tool_call(WRONG), tool_call(RIGHT, call_id="c2"), text(GOOD)])
    trace = []
    assert run_agent("我吃葷，想吃水餃", llm, trace, mode="after") == GOOD
    val = [t for t in trace if t["type"] == "validation"]
    assert len(val) == 1 and val[0]["action"] == "ask_llm_to_fix"
    obs = [t for t in trace if t["type"] == "observation"]
    assert obs[0]["result"]["status"] == "invalid_arguments"
    assert obs[1]["result"]["conditions"]["veg"] is None


def test_after_mode_sanitizes_when_llm_repeats_mistake():
    llm = FakeLLM([tool_call(WRONG), tool_call(WRONG, call_id="c2"), text(GOOD)])
    trace = []
    run_agent("我吃葷，想吃水餃", llm, trace, mode="after")
    assert [v["action"] for v in trace if v["type"] == "validation"] == ["ask_llm_to_fix", "auto_fixed"]
    last = [t for t in trace if t["type"] == "observation"][-1]
    assert last["arguments_used"] == {"keyword": "水餃"}


def test_after_mode_runs_sanitized_query_when_llm_gives_up_after_rejection():
    llm = FakeLLM([tool_call(WRONG), text("抱歉，我查不到"), text(GOOD)])
    trace = []
    ans = run_agent("我吃葷，想吃水餃", llm, trace, mode="after")
    obs = [t for t in trace if t["type"] == "observation"]
    assert obs[0]["result"]["status"] == "invalid_arguments"
    assert obs[1]["arguments_used"] == {"keyword": "水餃"} and obs[1]["result"]["status"] == "ok"
    assert "水餃" in ans


def test_correct_arguments_pass_straight_through():
    llm = FakeLLM([tool_call(RIGHT), text(GOOD)])
    trace = []
    run_agent("我吃葷，想吃水餃", llm, trace, mode="after")
    assert not any(t["type"] == "validation" for t in trace)
    assert sum(t["type"] == "llm_call" for t in trace) == 2


@pytest.mark.parametrize("user,args,expected", [
    ("我吃葷，想吃水餃", {"category": "葷食", "keyword": "水餃", "veg": "vegetarian"}, {"keyword": "水餃"}),
    ("我吃素，朋友吃葷，想吃麵，100元以內", {"category": "麵", "veg": "vegetarian", "max_price": 100},
     {"category": "麵", "veg": "mixed", "max_price": 100}),
    ("想吃壽喜燒", {"category": "壽喜燒"}, {"keyword": "壽喜燒"}),
    ("我想吃麵", {"category": "麵", "max_price": 100}, {"category": "麵"}),
    ("想吃餛飩，預算八十", {"category": "麵", "keyword": "餛飩", "max_price": 80}, {"keyword": "餛飩", "max_price": 80}),
    ("想吃壽喜燒", {"category": "火鍋", "keyword": "壽喜燒"}, {"keyword": "壽喜燒"}),
    ("我不吃肉，想吃粥", {"veg": "vegetarian", "keyword": "粥"}, {"veg": "vegetarian", "category": "粥"}),
])
def test_sanitize_repairs_known_mistakes(user, args, expected):
    problems = check_arguments(user, args)
    assert problems
    assert sanitize_arguments(args, problems) == expected


@pytest.mark.parametrize("user,args", [
    ("我吃素，不吃葷，想吃飯", {"veg": "vegetarian", "category": "飯"}),
    ("想吃麵，不超過兩百", {"category": "麵", "max_price": 200}),
    ("今天不知道吃什麼", {}),
    ("我不吃肉，想吃粥", {"veg": "vegetarian", "category": "粥"}),
    ("想吃麵，有沒有餛飩", {"category": "麵", "keyword": "餛飩"}),
    ("我想吃咖喱飯 葷素一起的", {"category": "飯", "veg": "mixed", "keyword": "咖喱"}),
])
def test_correct_arguments_are_not_flagged(user, args):
    assert check_arguments(user, args) == []


# ---------- 作業 3-2：答案核對 ----------

def _noodle_result():
    return find_restaurant(category="麵", veg="vegetarian", max_price=100)


def test_answer_check_accepts_grounded_answer():
    r = _noodle_result()
    assert check_answer(render_answer(r), r) == []


def test_answer_check_catches_dish_moved_to_other_shop():
    r = {"status": "ok", "mode": "search", "conditions": {"max_price": 100}, "total_matches": 2, "results": [
        {"店名": "潮素滷", "最低價": 60, "最高價": 220, "verification": "dish",
         "matched_dishes": [{"餐點": "炸醬麵", "價格": 60, "素食": "全素"}]},
        {"店名": "白甘蔗創意牛肉麵", "最低價": 90, "最高價": 190, "verification": "shop_only", "matched_dishes": []}]}
    bad = "潮素滷有炸醬麵 60 元。白甘蔗創意牛肉麵有炸醬麵，請到現場確認。"
    assert any("白甘蔗" in p and "炸醬麵" in p for p in check_answer(bad, r))


def test_answer_check_catches_omitted_foreign_shop_and_price():
    r = _noodle_result()
    first = r["results"][0]["店名"].split("（")[0].split(" ")[0]
    text_ = "".join(check_answer(first + " 的麵 7 元。吉購吉也不錯。", r))
    assert "沒有出現在回答裡" in text_ and "吉購吉" in text_ and "7 元" in text_


def test_answer_without_veg_type_is_flagged_when_veg_requested():
    v = _noodle_result()
    shop = v["results"][0]
    d = shop["matched_dishes"][0]
    bad = "".join(f"{r['店名']} " for r in v["results"]) + f"{shop['店名']} {d['餐點']} {d['價格']} 元"
    assert any("沒有寫出素食種類" in p for p in check_answer(bad, v))


def test_rendered_answer_shows_veg_type_only_when_veg_requested():
    v = find_restaurant(category="飯", veg="vegetarian", max_price=100)
    assert "（全素）" in render_answer(v) and "（鍋邊素）" in render_answer(v)
    assert "（鍋邊素）" not in render_answer(find_restaurant(category="麵", max_price=120))


def test_rendered_answer_says_how_many_are_shown():
    r = find_restaurant(category="麵", max_price=120)
    assert r["total_matches"] > len(r["results"])
    assert f"共 {r['total_matches']} 間，以下列出前 {len(r['results'])} 間" in render_answer(r)


def test_after_mode_asks_llm_to_rewrite_bad_answer_then_accepts():
    good = render_answer(_noodle_result())
    llm = FakeLLM([tool_call(json.dumps({"category": "麵", "veg": "vegetarian", "max_price": 100})),
                   text("只推薦湘泊苑"), text(good)])
    trace = []
    assert run_agent("我吃素，想吃麵，100元以內", llm, trace, mode="after") == good
    assert [t["action"] for t in trace if t["type"] == "answer_check"] == ["ask_llm_to_rewrite"]
    assert llm.seen[-1][-1]["role"] == "user" and "對不上" in llm.seen[-1][-1]["content"]


def test_after_mode_falls_back_to_rendered_answer():
    args = json.dumps({"category": "麵", "veg": "vegetarian", "max_price": 100})
    llm = FakeLLM([tool_call(args), text("亂講一通"), text("還是亂講")])
    trace = []
    ans = run_agent("我吃素，想吃麵，100元以內", llm, trace, mode="after")
    assert [t["action"] for t in trace if t["type"] == "answer_check"] == ["ask_llm_to_rewrite", "auto_rendered"]
    assert "符合條件的店" in ans


def test_before_mode_never_checks_answer():
    llm = FakeLLM([tool_call(json.dumps({"category": "麵"})), text("亂講一通")])
    trace = []
    assert run_agent("想吃麵", llm, trace, mode="before") == "亂講一通"
    assert not any(t["type"] == "answer_check" for t in trace)


def test_after_mode_renders_answer_if_llm_fails_after_tool_result():
    args = json.dumps({"category": "麵", "veg": "vegetarian", "max_price": 100})
    trace = []
    ans = run_agent("我吃素，想吃麵，100元以內", FakeLLM([tool_call(args), LLMError("timed out")]), trace, mode="after")
    assert "符合條件的店" in ans and any(t["type"] == "llm_error" for t in trace)


def test_before_mode_still_reports_llm_error():
    llm = FakeLLM([tool_call(json.dumps({"category": "麵"})), LLMError("timed out")])
    assert "連不上" in run_agent("想吃麵", llm, mode="before")


def test_variant_character_is_accepted_by_validator_and_answer_check():
    assert check_arguments("我想吃咖喱飯 葷素一起的", {"category": "飯", "veg": "mixed", "keyword": "咖喱"}) == []
    r = find_restaurant(keyword="咖哩飯")
    assert check_answer(render_answer(r).replace("咖哩", "咖喱"), r) == []


# ---------- 顯示 ----------

def test_compact_trace_hides_raw_tool_json_but_full_trace_shows_it():
    trace = []
    run_agent("想吃麵", FakeLLM([tool_call(json.dumps({"category": "麵"})), text("x")]), trace, mode="before")
    assert "找到" in format_trace_compact(trace) and "matched_dishes" not in format_trace_compact(trace)
    assert "matched_dishes" in format_trace(trace)
