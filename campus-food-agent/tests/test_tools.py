"""餐廳查詢工具的測試（不需要 LLM）。執行：python -m pytest"""
import os
import shutil

import pytest

from src.tools import find_restaurant, load_dishes, MAX_RESULTS


def names(r):
    return [x["店名"] for x in r["results"]]


def test_no_condition_lists_options():
    r = find_restaurant()
    assert r["status"] == "ok" and r["mode"] == "browse"
    assert "麵" in r["options"] and r["shop_count"] == 29


def test_category_only():
    r = find_restaurant(category="火鍋")
    assert r["status"] == "ok"
    assert all("火鍋" in x["類型"] for x in r["results"])


def test_vegetarian_only_returns_shops_with_veg():
    r = find_restaurant(veg="vegetarian")
    assert r["total_matches"] == 22
    assert all(x["素食選項"] == "有" for x in r["results"])


def test_mixed_needs_veg_and_meat():
    r = find_restaurant(veg="mixed")
    assert r["status"] == "ok"
    assert all(x["素食選項"] == "有" and x["賣葷食"] == "是" for x in r["results"])
    # 整間素食的店不賣葷食，不該出現
    assert not {"益柔廚房", "好素連連"} & set(names(r))


def test_max_price_filters_by_lowest_price():
    # 沒有餐點資料的店看店家最低價；有餐點資料的店改看餐點價格（見 test_dishes.py）
    dishes = load_dishes()
    r = find_restaurant(category="飯", max_price=60)
    for x in r["results"]:
        if x["店名"] in dishes:
            assert any(d["價格"] <= 60 for d in dishes[x["店名"]])
        else:
            assert x["最低價"] is not None and x["最低價"] <= 60


def test_price_unknown_shop_not_matched_when_budget_given():
    # 珍城自助餐沒有價格，指定預算時不能被推薦
    r = find_restaurant(category="湯", max_price=500)
    assert "珍城自助餐（大義店）" not in names(r)
    # 沒給預算就找得到
    assert "珍城自助餐（大義店）" in names(find_restaurant(category="湯"))


def test_combined_conditions():
    r = find_restaurant(category="麵", veg="mixed", max_price=100)
    for x in r["results"]:
        assert "麵" in x["類型"] and x["素食選項"] == "有" and x["賣葷食"] == "是" and x["最低價"] <= 100


def test_max_results_limit():
    assert len(find_restaurant(veg="vegetarian")["results"]) == MAX_RESULTS


def test_max_price_as_string_is_accepted():
    assert find_restaurant(category="麵", max_price="100")["status"] == "ok"


def test_no_match_does_not_invent():
    r = find_restaurant(category="披薩", max_price=50)
    assert r["status"] == "no_match" and "results" not in r


def test_bad_arguments_return_error_not_exception():
    assert find_restaurant(veg="vegan")["status"] == "error"
    assert find_restaurant(max_price="很便宜")["status"] == "error"
    assert find_restaurant(max_price=-5)["status"] == "error"


def test_missing_data_file(monkeypatch, tmp_path):
    monkeypatch.setenv("RESTAURANT_CSV", str(tmp_path / "not_here.csv"))
    r = find_restaurant(category="麵")
    assert r["status"] == "error" and "找不到" in r["message"]


def test_broken_data_file(monkeypatch, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("名稱,價格\n某店,100\n", encoding="utf-8")
    monkeypatch.setenv("RESTAURANT_CSV", str(bad))
    assert find_restaurant(category="麵")["status"] == "error"


def test_unconfirmed_veg_not_matched(monkeypatch, tmp_path):
    csv_text = ("店名,類型,賣葷食,素食選項,素食類型,最低價,最高價,位置,備註\n"
                "A店,麵,是,待確認,,50,80,x,\nB店,麵,是,有,蛋奶素,60,90,x,\n")
    p = tmp_path / "r.csv"
    p.write_text(csv_text, encoding="utf-8")
    monkeypatch.setenv("RESTAURANT_CSV", str(p))
    for mode in ("vegetarian", "mixed"):
        assert names(find_restaurant(category="麵", veg=mode)) == ["B店"]
