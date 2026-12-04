import json

from desk import tools


def test_calculator_arithmetic():
    result = tools.calculate("(340 * 1875) * (1 - 0.12)")
    assert result["ok"] is True
    assert result["data"]["result"] == 561000


def test_calculator_rejects_code():
    result = tools.calculate("__import__('os').system('whoami')")
    assert result["ok"] is False


def test_calculator_divide_by_zero():
    result = tools.calculate("10 / 0")
    assert result["ok"] is False
    assert result["error"]["type"] == "calculation_error"


def test_get_known_order():
    result = tools.get_order("MS-10422")
    assert result["ok"] is True
    assert result["data"]["status"] == "in_transit"


def test_unknown_order_is_structured_error():
    result = tools.get_order("MS-99999")
    assert result["ok"] is False
    assert result["error"]["type"] == "not_found"


def test_exact_sku_stock():
    result = tools.check_stock("MS-VLV0200")
    assert result["ok"] is True
    assert result["data"]["stock"] == 744


def test_unknown_sku_is_structured_error():
    result = tools.check_stock("MS-DOESNOTEXIST")
    assert result["ok"] is False
    assert result["error"]["type"] == "not_found"


def test_catalog_search():
    result = tools.search_catalog("2-inch Brass Ball Valve", {"category": "Valves", "min_price": None, "max_price": None, "in_stock": None})
    assert result["ok"] is True
    assert result["data"]["results"][0]["sku"] == "MS-VLV0200"


def test_tool_failure_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "LOG_PATH", tmp_path / "calls.jsonl")
    result = tools.execute_tool("get_order", {"order_id": "MS-99999"})
    assert result["ok"] is False
    row = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip())
    assert row["tool"] == "get_order"
    assert row["result_ok"] is False


def test_unknown_tool_returns_error():
    result = tools.execute_tool("delete_order", {})
    assert result["ok"] is False
    assert result["error"]["type"] == "unknown_tool"
