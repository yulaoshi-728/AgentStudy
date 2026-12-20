from agent_learning.tools import execute_tool


def test_get_current_time() -> None:
    result = execute_tool("get_current_time", "{}")
    assert "datetime" in result
    assert "weekday" in result


def test_calculate() -> None:
    result = execute_tool("calculate", '{"expression": "23 * 17"}')
    assert result["result"] == 391


def test_calculate_precedence() -> None:
    result = execute_tool("calculate", '{"expression": "1 + 2 * 3"}')
    assert result["result"] == 7


def test_calculate_rejects_code() -> None:
    result = execute_tool("calculate", '{"expression": "__import__(\'os\')"}')
    assert "error" in result


def test_missing_expression() -> None:
    result = execute_tool("calculate", "{}")
    assert "缺少必填参数" in result["error"]


def test_invalid_json() -> None:
    result = execute_tool("calculate", "{bad json")
    assert "error" in result


def test_unexpected_argument() -> None:
    result = execute_tool("get_current_time", '{"extra": 1}')
    assert "未定义参数" in result["error"]


def test_unknown_tool() -> None:
    result = execute_tool("not_a_tool", "{}")
    assert "未知工具" in result["error"]


def test_search_library_rules_finds_overdue_section() -> None:
    result = execute_tool(
        "search_library_rules",
        '{"query": "罚金怎么算？"}',
    )
    assert result["results"]
    assert result["results"][0]["chunk_index"] == 2
    assert "逾期与赔偿" in result["results"][0]["headings"]


def test_search_library_rules_top_k_range() -> None:
    result = execute_tool(
        "search_library_rules",
        '{"query": "罚金怎么算？", "top_k": 5}',
    )
    assert "不能大于 3" in result["error"]
