"""餐點層級驗證的測試。

前半用自己造的小資料（tmp_path），規則一目了然；後半用真實的 data/dishes.csv。
"""
import csv

import pytest

from src.tools import find_restaurant, load_dishes, load_restaurants

SHOPS = ("店名,類型,賣葷食,素食選項,素食類型,最低價,最高價,位置,備註\n"
         "A店,麵,是,有,鍋邊素,50,120,x,\n"        # 有餐點資料：有素食麵 80
         "B店,麵,是,有,蛋奶素,40,150,x,\n"        # 有餐點資料：全部餐點都比預算貴
         "C店,麵,是,有,蛋奶素,60,100,x,\n"        # 沒有餐點資料
         "D店,飯,是,有,全素,60,100,x,\n")         # 有餐點資料：素食標示待確認
DISHES = ("店名,餐點,價格,素食,備註\n"
          "A店,蔬菜麵,80,全素,\nA店,牛肉麵,120,葷,\n"
          "B店,海鮮麵,150,葷,\nB店,滷肉麵,130,葷,\n"
          "D店,蛋炒飯,70,待確認,\nD店,雞肉飯,90,葷,\n")


@pytest.fixture
def small(monkeypatch, tmp_path):
    (tmp_path / "r.csv").write_text(SHOPS, encoding="utf-8")
    (tmp_path / "d.csv").write_text(DISHES, encoding="utf-8")
    monkeypatch.setenv("RESTAURANT_CSV", str(tmp_path / "r.csv"))
    monkeypatch.setenv("DISHES_CSV", str(tmp_path / "d.csv"))
    return tmp_path


def by_name(r):
    return {x["店名"]: x for x in r["results"]}


def test_dish_price_overrides_shop_lowest_price(small):
    # B店最低價 40 看起來符合 100 元，但餐點最便宜 130，餐點資料為準，要排除
    r = find_restaurant(category="麵", max_price=100)
    assert set(by_name(r)) == {"A店", "C店"}


def test_veg_dish_verified(small):
    r = find_restaurant(category="麵", veg="vegetarian", max_price=100)
    a = by_name(r)["A店"]
    assert a["verification"] == "dish"
    assert [d["餐點"] for d in a["matched_dishes"]] == ["蔬菜麵"]


def test_no_dish_data_falls_back_to_shop_level(small):
    c = by_name(find_restaurant(category="麵", veg="vegetarian", max_price=100))["C店"]
    assert c["verification"] == "shop_only" and c["matched_dishes"] == [] and "現場確認" in c["note"]


def test_dish_verified_shops_come_first(small):
    r = find_restaurant(category="麵", veg="vegetarian", max_price=100)
    assert r["results"][0]["店名"] == "A店"


def test_unconfirmed_dish_is_not_counted_as_vegetarian(small):
    d = by_name(find_restaurant(category="飯", veg="vegetarian"))["D店"]
    assert d["verification"] == "shop_only"  # 蛋炒飯是待確認，不能算餐點已驗證
    assert d["matched_dishes"] == []


def test_meat_dish_never_matches_vegetarian(small):
    r = find_restaurant(keyword="牛肉麵", veg="vegetarian")
    assert r["status"] == "no_match"


def test_keyword_search(small):
    r = find_restaurant(keyword="海鮮")
    assert [x["店名"] for x in r["results"]] == ["B店"]
    assert r["results"][0]["matched_dishes"][0]["價格"] == 150


def test_keyword_respects_price(small):
    assert find_restaurant(keyword="海鮮", max_price=100)["status"] == "no_match"


def test_keyword_reports_shops_without_dish_data(small):
    r = find_restaurant(keyword="餛飩")
    assert r["status"] == "no_match" and r["unsearched_shops"] == 1  # 只有 C店 沒有餐點資料


def test_missing_dishes_file_is_not_an_error(small, monkeypatch):
    monkeypatch.setenv("DISHES_CSV", str(small / "nope.csv"))
    r = find_restaurant(category="麵", max_price=100)
    assert r["status"] == "ok"
    assert all(x["verification"] == "shop_only" for x in r["results"])


def test_broken_dishes_file_returns_error(small, monkeypatch):
    (small / "bad.csv").write_text("名稱,價錢\nx,1\n", encoding="utf-8")
    monkeypatch.setenv("DISHES_CSV", str(small / "bad.csv"))
    assert find_restaurant(category="麵")["status"] == "error"


def test_bad_keyword_type():
    assert find_restaurant(keyword=123)["status"] == "error"


# ---- 真實資料 ----

def test_real_dishes_belong_to_real_shops():
    shops = {r["店名"] for r in load_restaurants()}
    assert set(load_dishes()) <= shops


def test_real_dishes_have_valid_fields():
    allowed = {"全素", "奶素", "蛋奶素", "鍋邊素", "五辛素", "素食", "葷", "待確認"}
    for shop, ds in load_dishes().items():
        for d in ds:
            assert d["素食"] in allowed, (shop, d)
            assert d["價格"] is not None and d["價格"] > 0, (shop, d)


def test_real_vegetarian_under_60_is_verified():
    r = find_restaurant(veg="vegetarian", max_price=60)
    verified = [x for x in r["results"] if x["verification"] == "dish"]
    assert verified
    for x in verified:
        assert x["matched_dishes"]
        assert all(d["價格"] <= 60 and d["素食"] in ("全素", "奶素", "蛋奶素", "鍋邊素", "五辛素")
                   for d in x["matched_dishes"])


def test_real_non_vegetarian_shop_veg_dishes_are_pot_edge_veg():
    # 老師／使用者說明：非全素店的素食餐點是鍋邊素
    r = find_restaurant(keyword="野菜丼", veg="vegetarian")
    assert r["results"][0]["matched_dishes"][0]["素食"] == "鍋邊素"


def test_real_mock_meat_name_is_vegetarian_dish():
    # 「雞」是素料名稱，餐點標示是全素；葷的餐點不能被當素食
    r = find_restaurant(keyword="雞柳", veg="vegetarian")
    assert r["results"][0]["matched_dishes"][0]["素食"] == "全素"
    assert find_restaurant(keyword="排骨麵", veg="vegetarian")["status"] == "no_match"


def _names(r):
    return [d["餐點"] for x in r.get("results", []) for d in x["matched_dishes"]]


def test_noodle_category_requires_a_noodle_dish():
    r = find_restaurant(category="麵", max_price=100)
    assert r["status"] == "ok"
    assert not any("麵包" in n for n in _names(r))
    for shop in r["results"]:
        if shop["verification"] == "dish":
            assert all(("麵" in n.replace("麵包", "") or "粉" in n) for n in [d["餐點"] for d in shop["matched_dishes"]])


def test_rice_category_does_not_list_noodle_only_dishes():
    r = find_restaurant(category="飯", max_price=80)
    assert all("飯" in n or "丼" in n or "便當" in n for n in _names(r))


def test_results_with_more_matching_dishes_rank_first():
    r = find_restaurant(category="麵", max_price=120)
    counts = [len(x["matched_dishes"]) for x in r["results"]]
    assert counts == sorted(counts, reverse=True)
    assert "_rank" not in r["results"][0]


def test_variant_character_curry_is_found():
    a, b = find_restaurant(keyword="咖喱飯"), find_restaurant(keyword="咖哩飯")
    assert a["status"] == "ok" and a["total_matches"] == b["total_matches"] > 0
    assert find_restaurant(category="咖喱飯", veg="mixed")["status"] == "ok"
