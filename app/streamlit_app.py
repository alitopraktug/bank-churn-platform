"""Demo UI: portfolio dashboard + 'talk to your data' + policy Q&A. Run: streamlit run app/streamlit_app.py"""
import json

import duckdb
import streamlit as st

from bcp import config
from bcp.genai import llm, rag, text_to_sql

st.set_page_config(page_title="Bank Churn Platform", layout="wide")
st.title("Bank Churn & Retention Platform")

tab_dash, tab_sql, tab_rag, tab_mon = st.tabs(
    ["Portfolio", "Ask your data (Text-to-SQL)", "Policy assistant (RAG)", "Model monitoring"])

with tab_dash:
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        bands = con.sql("select risk_band, count(*) n, round(avg(churn_probability),3) avg_p "
                        "from gold.churn_scores group by 1 order by avg_p desc").df()
        seg = con.sql("select segment, count(*) customers, round(avg(churn_probability),3) avg_churn_p "
                      "from gold.churn_scores group by 1 order by 3 desc").df()
        top = con.sql("select customer_id, segment, city, churn_probability from gold.churn_scores "
                      "order by churn_probability desc limit 20").df()
    meta = json.loads((config.ARTIFACTS / "model_meta.json").read_text())
    c1, c2, c3 = st.columns(3)
    c1.metric("Champion model", f"{meta['model']} v{meta['version']}")
    c2.metric("Holdout AUC", meta["metrics"]["auc"])
    c3.metric("Top-10% lift", f"{meta['metrics']['lift_top10']}x")
    st.subheader("Customers by risk band")
    st.dataframe(bands, hide_index=True)
    st.subheader("Average churn probability by segment")
    st.bar_chart(seg, x="segment", y="avg_churn_p")
    st.subheader("Top 20 customers to call this week")
    st.dataframe(top, hide_index=True)

with tab_sql:
    if not llm.available():
        st.info("Set ANTHROPIC_API_KEY to enable this tab. You can still run read-only SQL below.")
    q = st.text_input("Question", "Hangi şehirde yüksek riskli müşteri sayısı en fazla?")
    if st.button("Ask", disabled=not llm.available()):
        out = text_to_sql.ask(q)
        st.write(out["answer"])
        st.code(out["sql"], language="sql")
        st.dataframe(out["result"], hide_index=True)
    with st.expander("Run your own SQL (read-only, gold schema)"):
        sql = st.text_area("SQL", "select segment, avg(churned) churn_rate from gold.training_set group by 1")
        if st.button("Run"):
            try:
                st.dataframe(text_to_sql.run_sql(sql), hide_index=True)
            except ValueError as e:
                st.error(str(e))

with tab_rag:
    q = st.text_input("Question about policies / products", "What can we offer a high-risk affluent customer?")
    if st.button("Search"):
        out = rag.answer(q)
        if out["answer"]:
            st.write(out["answer"])
        for c in out["context"]:
            st.caption(f"{c['source']} # {c['heading']}  (similarity {c['score']})")
            st.text(c["text"])

with tab_mon:
    path = config.REPORTS / "drift_report.json"
    if path.exists():
        rep = json.loads(path.read_text())
        st.metric("Score PSI", rep["score_psi"], help="<0.1 stable, 0.1-0.2 moderate, >0.2 alert")
        st.write("Retrain recommended:", rep["retrain_recommended"], "| Drifted:", rep["drifted_features"])
        st.bar_chart(rep["feature_psi"])
    else:
        st.info("Run `make monitor` first.")
