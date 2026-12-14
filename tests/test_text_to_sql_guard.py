import pytest

from bcp.genai.text_to_sql import extract_sql, validate_sql


@pytest.mark.parametrize("sql", [
    "select * from gold.churn_scores",
    "with x as (select * from gold.training_set) select segment, count(*) from x group by 1",
])
def test_allows_read_only_gold_queries(sql):
    assert validate_sql(sql).lower().startswith(("select", "with"))
    assert "limit" in validate_sql(sql).lower()


@pytest.mark.parametrize("sql", [
    "drop table gold.churn_scores",
    "select 1; delete from gold.churn_scores",
    "select * from read_csv('/etc/passwd')",
    "select * from bronze_customers",
    "select * from main.secret",
    "attach 'x.db'",
])
def test_blocks_dangerous_queries(sql):
    with pytest.raises(ValueError):
        validate_sql(sql)


def test_extract_sql_from_markdown():
    assert extract_sql("Here:\n```sql\nselect 1;\n```") == "select 1"
