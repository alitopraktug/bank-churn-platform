"""Ask the warehouse questions in Turkish or English.

Flow: question -> LLM writes SQL (given the gold schema) -> safety guard -> run on a
READ-ONLY connection -> LLM explains the result in business language.
"""
from __future__ import annotations

import re

import duckdb
import pandas as pd

from bcp import config
from bcp.genai import llm

ALLOWED_SCHEMAS = ("gold",)
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|install|load|"
    r"pragma|set|call|grant|truncate|replace)\b|read_csv|read_parquet|read_json|glob\(", re.I)
MAX_ROWS = 200


def schema_description() -> str:
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        cols = con.execute(
            "select table_schema, table_name, column_name, data_type from information_schema.columns "
            "where table_schema in ('gold') order by table_name, ordinal_position").fetchall()
    lines, current = [], None
    for schema, table, col, typ in cols:
        if (schema, table) != current:
            current = (schema, table)
            lines.append(f"\n{schema}.{table}:")
        lines.append(f"  - {col} {typ}")
    return "\n".join(lines)


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.+?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip().rstrip(";").strip()


def validate_sql(sql: str) -> str:
    """Raise ValueError unless sql is a single read-only SELECT over the gold schema."""
    s = sql.strip().rstrip(";")
    if ";" in s:
        raise ValueError("Only a single statement is allowed.")
    if not re.match(r"^\s*(select|with)\b", s, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    if FORBIDDEN.search(s):
        raise ValueError("Query contains a forbidden keyword or function.")
    tables = re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w.]*)", s, re.I)
    ctes = {c.lower() for c in re.findall(r"\b(\w+)\s+as\s*\(", s, re.I)}
    for t in tables:
        if t.lower() in ctes:
            continue
        if "." not in t or t.split(".")[0].lower() not in ALLOWED_SCHEMAS:
            raise ValueError(f"Table '{t}' is not allowed; use gold.<table>.")
    if not re.search(r"\blimit\s+\d+\s*$", s, re.I):
        s = f"{s}\nlimit {MAX_ROWS}"
    return s


def run_sql(sql: str) -> pd.DataFrame:
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        return con.execute(validate_sql(sql)).df()


SYSTEM_SQL = """You are a senior analytics engineer at a bank. Write ONE DuckDB SQL SELECT query
that answers the user's question using only these tables:
{schema}

Notes: churned=1 means the customer left. gold.churn_scores has the latest model scores
(churn_probability 0-1, risk_band low/medium/high). Always use schema-qualified names (gold.x).
Return only the SQL in a ```sql block."""

SYSTEM_EXPLAIN = """You are a data consultant presenting to a bank's retention team. Answer the
question in 2-4 sentences in the same language as the question, citing the key numbers.
Do not invent numbers that are not in the result."""


def ask(question: str) -> dict:
    sql = extract_sql(llm.complete(SYSTEM_SQL.format(schema=schema_description()), question))
    safe_sql = validate_sql(sql)
    df = run_sql(safe_sql)
    answer = llm.complete(SYSTEM_EXPLAIN,
                          f"Question: {question}\n\nSQL:\n{safe_sql}\n\nResult:\n{df.head(30).to_csv(index=False)}")
    return {"question": question, "sql": safe_sql, "result": df, "answer": answer}


if __name__ == "__main__":
    import sys
    out = ask(" ".join(sys.argv[1:]) or "Which segment has the highest churn rate?")
    print(out["sql"], "\n", out["result"].head(), "\n\n", out["answer"])
