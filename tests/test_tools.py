import json
import math

import pytest

from raildoc import calculators


def test_equilibrium_cant_formula():
    # 11.8 * 160^2 / 1200 = 251.7 mm
    assert calculators.equilibrium_cant(160, 1200) == pytest.approx(251.73, abs=0.01)


def test_min_radius_and_max_speed_are_inverse():
    r = calculators.min_curve_radius(200, 160, 130)
    assert calculators.max_speed(r, 160, 130) == pytest.approx(200)


def test_check_curve_flags_excess_deficiency():
    res = calculators.check_curve(160, 1200, 100, max_cant_mm=160, max_deficiency_mm=130)
    assert res["cant_deficiency_mm"] == pytest.approx(151.7, abs=0.1)
    assert res["applied_cant_ok"] and not res["cant_deficiency_ok"] and not res["passes"]


def test_calculators_reject_bad_input():
    with pytest.raises(ValueError):
        calculators.equilibrium_cant(100, 0)


def test_gradient_check():
    res = calculators.gradient_check(rise_m=10, length_m=1000, max_gradient_permille=12.5)
    assert res == {"gradient_permille": 10.0, "limit_permille": 12.5, "passes": True}


def test_search_tool_includes_citations(services):
    out = services.toolbox.search_documents("maximum cant deficiency freight", top_k=2)
    assert "[RTDG-01_Track_Alignment.pdf, p. 1, § 2.2 Cant and Cant Deficiency]" in out


def test_lookup_parameter_tool(services):
    out = services.toolbox.lookup_parameter("cant deficiency")
    assert "Maximum cant deficiency: 130 mm (conventional passenger trains)" in out
    assert "Maximum cant deficiency: 100 mm (freight trains)" in out


def test_sql_tool_answers_structured_questions(services):
    rows = json.loads(services.toolbox.run_sql("SELECT name, value FROM parameters WHERE unit = '‰' ORDER BY value DESC"))
    assert rows[0] == {"name": "Maximum gradient", "value": 40.0}


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM parameters",
        "DROP TABLE documents",
        "SELECT 1; DELETE FROM parameters",
        "UPDATE parameters SET value = 0",
    ],
)
def test_sql_tool_is_read_only(services, sql):
    before = services.db.run_readonly_sql("SELECT COUNT(*) AS n FROM parameters")[0]["n"]
    out = services.toolbox.run_sql(sql)
    assert out.startswith("SQL error")
    assert services.db.run_readonly_sql("SELECT COUNT(*) AS n FROM parameters")[0]["n"] == before


def test_sql_readonly_connection_blocks_writes_inside_cte(services):
    # passes the regex (starts with WITH) but SQLite's read-only mode still refuses it
    out = services.toolbox.run_sql("WITH x AS (SELECT 1) DELETE FROM parameters")
    assert out.startswith("SQL error")


def test_curve_tool_returns_json(services):
    out = json.loads(services.toolbox.check_curve_design(120, 800, 120, 160, 130))
    assert out["passes"] is True
    assert math.isclose(out["equilibrium_cant_mm"], 212.4, abs_tol=0.1)


def test_list_documents_tool(services):
    out = services.toolbox.list_documents()
    assert out.count("- RTDG-") == 3
