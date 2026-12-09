"""
Step 4 - H1BCompass Streamlit dashboard  (owner: Jelciya)

Run:  streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data" / "processed", ROOT / "outputs"
sys.path.append(str(ROOT))

st.set_page_config(page_title="H1BCompass", page_icon="🧭", layout="wide")


@st.cache_data
def load():
    need = [PROC / "employer_year.parquet", PROC / "employer_names.parquet", OUT / "metrics.json"]
    if not all(p.exists() for p in need):
        return None
    d = {
        "ey": pd.read_parquet(PROC / "employer_year.parquet"),
        "names": pd.read_parquet(PROC / "employer_names.parquet"),
        "soc": pd.read_parquet(PROC / "employer_soc.parquet"),
        "state": pd.read_parquet(PROC / "employer_state.parquet"),
        "metrics": json.loads((OUT / "metrics.json").read_text()),
        "importance": pd.read_csv(OUT / "feature_importance.csv"),
        "forecast": pd.read_csv(OUT / "forecast.csv") if (OUT / "forecast.csv").exists() else pd.DataFrame(),
    }
    d["ey"] = d["ey"].merge(d["names"][["employer_key", "employer_name"]], on="employer_key", how="left")
    return d


@st.cache_resource
def load_assistant():
    from src.assistant import Assistant
    return Assistant()


def band(p: float) -> str:
    return "High" if p >= 0.75 else "Medium" if p >= 0.4 else "Low"


data = load()
st.title("🧭 H1BCompass")
st.caption("Sponsorship likelihood and employer insight tool, built on public DOL LCA disclosure data. "
           "Scores show how likely an employer is to file H-1B LCAs again based on its past filings. "
           "They are not a promise of sponsorship for any person or job.")

if data is None:
    st.error("No processed data found. Run `python run_pipeline.py` first.")
    st.stop()

ey, m = data["ey"], data["metrics"]
fy = m.get("forecast_year")
tab_ai, tab_search, tab_compare, tab_overview, tab_model, tab_about = st.tabs(
    ["🧭 Research assistant", "🔎 Employer search", "⚖️ Compare employers", "📊 Overview", "🤖 Model results & trust",
     "ℹ️ About"])
assistant = load_assistant()


def year_frame(counts: dict) -> pd.DataFrame:
    df = pd.DataFrame(counts)
    df.index = [f"FY{y}" for y in df.index]
    return df


# ---------------------------------------------------------------- Research assistant
with tab_ai:
    st.subheader("Ask about employers, trends and evidence")
    st.caption("Every answer is built from the verified LCA tables. Facts are cited as [E1], [E2]... and listed "
               "under Evidence. If an AI key is set, an LLM rewrites the answer in plain language, and a grounding "
               "check rejects any rewrite that uses a number not found in the evidence.")
    examples = ["", "How many H-1B LCAs did Microsoft file in FY2023?", "Compare Infosys vs Accenture vs Cognizant",
                "Is Deloitte's H-1B filing growing or declining?", "Top employers for data scientists in Texas",
                "Top employers for software developers in California in FY2024",
                "Will Google sponsor me for H-1B?"]
    ex = st.selectbox("Try an example", examples)
    question = st.text_input("Your question", value=ex, key="ai_q")
    if question:
        with st.spinner("Checking the records..."):
            r = assistant.ask(question)
        if r["intent"] == "out_of_scope":
            st.warning("Outside scope: H1BCompass does not predict visa outcomes or give legal advice.")
        st.markdown(r["answer"])
        if r.get("chart"):
            st.line_chart(year_frame(r["chart"]))
        if r.get("table") is not None:
            st.bar_chart(r["table"].set_index("employer")["filings"])
        info = st.columns(3)
        info[0].caption(f"Question type: **{r['intent']}**")
        info[1].caption(f"Answer mode: **{r['backend']}**")
        info[2].caption(f"Numbers grounded in evidence: **{r['grounding']['grounded_rate']:.0%}**")
        if r.get("matches"):
            st.caption("Employer match: " + "; ".join(
                f"'{m[0]}' → {m[1]} (score {m[2]:.2f})" if len(m) == 3 else f"{m[0]} (score {m[1]:.2f})"
                for m in r["matches"][:4]))
        if r.get("uncertainty"):
            with st.container(border=True):
                st.markdown("**What to be careful about**")
                for u in r["uncertainty"]:
                    st.markdown(f"- {u}")
        with st.expander(f"Evidence ({len(r['evidence'])} items)"):
            for e in r["evidence"]:
                st.markdown(f"**[{e['id']}]** {e['text']}  \n<small>Source: {e['source']}</small>",
                            unsafe_allow_html=True)

# ---------------------------------------------------------------- Compare employers
with tab_compare:
    st.subheader("Compare employers side by side")
    totals_all = ey.groupby("employer_key")["n_filings"].sum().sort_values(ascending=False)
    options = totals_all.index[:3000].tolist()
    nm = data["names"].set_index("employer_key")["employer_name"]
    picks = st.multiselect("Pick 2 to 4 employers", options, default=options[:2], max_selections=4,
                           format_func=lambda k: f"{nm.get(k, k)} ({int(totals_all[k]):,})")
    if len(picks) >= 2:
        from src.assistant import Evidence
        ev = Evidence()
        ps = [assistant.profile(k, ev) for k in picks]
        st.line_chart(year_frame({p["name"]: p["counts"] for p in ps}), y_label="H-1B LCA filings")
        wage = pd.DataFrame({p["name"]: ey[ey["employer_key"] == p["key"]].set_index("year")["median_wage"] for p in ps})
        wage.index = [f"FY{y}" for y in wage.index]
        st.line_chart(wage, y_label="Median offered wage ($)")
        st.dataframe(pd.DataFrame({
            p["name"]: {"Total filings": f"{p['total']:,}", "Years active": f"{p['active']} of {len(assistant.years)}",
                        f"FY{assistant.last_year} filings": f"{p['latest']:,}", "Trend": p["trend"],
                        "Top occupation": p["top_soc"].index[0].title() if len(p["top_soc"]) else "n/a",
                        "Top state": p["top_state"].index[0] if len(p["top_state"]) else "n/a",
                        "Next-year estimate": f"{p['prob']:.0%}" if p["prob"] is not None else "n/a",
                        "Evidence strength": p["strength"]} for p in ps}), width="stretch")
        for p in ps:
            if p["caveats"]:
                st.caption(f"⚠️ {p['name']}: " + " ".join(p["caveats"]))


# ---------------------------------------------------------------- Employer search
with tab_search:
    q = st.text_input("Search an employer", placeholder="e.g. Microsoft, Infosys, University of North Texas")
    names = data["names"]
    totals = ey.groupby("employer_key")["n_filings"].sum()
    if q:
        hits = names[names["employer_name"].str.contains(q, case=False, regex=False)
                     | names["employer_key"].str.contains(q.upper(), regex=False)]
    else:
        hits = names[names["employer_key"].isin(totals.nlargest(25).index)]
    hits = hits.assign(total=hits["employer_key"].map(totals)).sort_values("total", ascending=False).head(50)

    if hits.empty:
        st.info("No employer matched. Try a shorter part of the name.")
    else:
        label = hits.apply(lambda r: f"{r.employer_name}  ({int(r.total):,} filings)", axis=1)
        choice = st.selectbox("Select employer", hits["employer_key"], format_func=dict(zip(hits["employer_key"], label)).get)
        e = ey[ey["employer_key"] == choice].sort_values("year")
        fc = data["forecast"]
        row = fc[fc["employer_key"] == choice] if not fc.empty else pd.DataFrame()

        c1, c2, c3, c4 = st.columns(4)
        if not row.empty:
            p = float(row["probability"].iloc[0])
            c1.metric(f"Likelihood of filing in FY{fy}", f"{p:.0%}", band(p))
        c2.metric("Total H-1B LCAs", f"{int(e['n_filings'].sum()):,}")
        c3.metric("Years active", f"{e['year'].nunique()} of {ey['year'].nunique()}")
        c4.metric("Last filed (FY)", int(e["year"].max()))

        from src.assistant import Evidence
        prof = assistant.profile(choice, Evidence())
        st.caption(f"Evidence strength: **{prof['strength']}** · Trend: **{prof['trend']}**"
                   + (f" · {prof['calib']}" if prof["calib"] else ""))
        for c in prof["caveats"]:
            st.caption(f"⚠️ {c}")
        n_var = int(names.loc[names["employer_key"] == choice, "name_variants"].iloc[0])
        if n_var > 1:
            st.caption(f"Combined {n_var} spellings of this employer's name.")

        all_years = pd.DataFrame({"year": range(int(ey["year"].min()), int(ey["year"].max()) + 1)})
        yearly = all_years.merge(e[["year", "n_filings", "median_wage"]], on="year", how="left").fillna({"n_filings": 0})
        yearly["year"] = yearly["year"].astype(str)
        left, right = st.columns(2)
        left.subheader("Filings per year")
        left.bar_chart(yearly.set_index("year")["n_filings"])
        right.subheader("Median annual wage ($)")
        right.line_chart(yearly.set_index("year")["median_wage"])

        soc = data["soc"][data["soc"]["employer_key"] == choice]
        state = data["state"][data["state"]["employer_key"] == choice]
        l2, r2 = st.columns(2)
        l2.subheader("Top occupations")
        l2.dataframe(soc.groupby("soc_title")["n"].sum().nlargest(10).rename("filings"), width="stretch")
        r2.subheader("Top worksite states")
        r2.dataframe(state.groupby("worksite_state")["n"].sum().nlargest(10).rename("filings"), width="stretch")

# ---------------------------------------------------------------- Overview
with tab_overview:
    by_year = ey.groupby("year").agg(filings=("n_filings", "sum"), employers=("employer_key", "nunique"))
    by_year.index = by_year.index.astype(str)
    a, b = st.columns(2)
    a.subheader("Total H-1B LCA filings per year")
    a.bar_chart(by_year["filings"])
    b.subheader("Number of filing employers per year")
    b.bar_chart(by_year["employers"])

    yr = st.select_slider("Year", options=sorted(ey["year"].unique()), value=int(ey["year"].max()))
    a, b = st.columns(2)
    top = (ey[ey["year"] == yr].nlargest(20, "n_filings")[["employer_name", "n_filings", "median_wage"]]
           .rename(columns={"employer_name": "Employer", "n_filings": "Filings", "median_wage": "Median wage"}))
    a.subheader(f"Top 20 employers, FY{yr}")
    a.dataframe(top, hide_index=True, width="stretch")
    st_year = data["state"][data["state"]["year"] == yr].groupby("worksite_state")["n"].sum().nlargest(15)
    b.subheader(f"Top worksite states, FY{yr}")
    b.bar_chart(st_year)

    if not data["forecast"].empty:
        st.subheader(f"Employers most likely to file in FY{fy}")
        f = data["forecast"].merge(data["names"][["employer_key", "employer_name"]], on="employer_key")
        f = f[f["total_past_filings"] >= 10].nlargest(25, "probability")
        st.dataframe(f[["employer_name", "probability", "total_past_filings", "years_active"]]
                     .rename(columns={"employer_name": "Employer", "probability": "Likelihood",
                                      "total_past_filings": "Past filings", "years_active": "Years active"}),
                     hide_index=True, width="stretch",
                     column_config={"Likelihood": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})

# ---------------------------------------------------------------- Model results
with tab_model:
    st.markdown(f"**Time-based split:** trained on target years {m['train_years']} "
                f"({m['n_train']:,} rows), tested on **{m['test_year']}** ({m['n_test']:,} employers). "
                f"Share of employers that filed again in the test year: {m['test_filed_rate']:.0%}.")
    res = pd.DataFrame(m["results"]).T
    res.columns = ["Precision", "Recall", "F1", "ROC-AUC"]
    st.dataframe(res.style.format("{:.3f}").highlight_max(axis=0, color="#cde8d6"), width="stretch")
    a, b = st.columns(2)
    a.subheader("F1 by model")
    a.bar_chart(res["F1"])
    b.subheader("ROC-AUC by model")
    b.bar_chart(res["ROC-AUC"])
    st.caption("Naive baseline = 'filed last year, so will file this year'. Its ROC-AUC is low because it gives only "
               "yes/no, not a ranking. ML thresholds are tuned on the last training year, never on the test year.")
    st.subheader(f"Most important features ({m['best_model']})")
    st.bar_chart(data["importance"].head(15).set_index("feature")["importance"], horizontal=True)

    cal = assistant.calibration
    if cal:
        st.subheader("Can you trust the percentages? (calibration)")
        cb = pd.DataFrame(cal["bins"])
        cb = cb[cb["n"] >= 20]
        cb.index = [f"{lo:.0%}-{hi:.0%}" for lo, hi in zip(cb["lo"], cb["hi"])]
        st.bar_chart(cb[["mean_score", "observed"]].rename(columns={"mean_score": "Predicted", "observed": "Actually filed"}),
                     stack=False)
        st.caption(f"Held-out FY{cal['test_year']}: Brier score {cal['brier']:.3f} vs {cal['brier_baseline']:.3f} for the "
                   "baseline (lower is better). Scores are calibrated on the last training year with isotonic regression.")
    ae = OUT / "assistant_eval.json"
    if ae.exists():
        e = json.loads(ae.read_text())
        st.subheader("Research assistant evaluation")
        c = st.columns(4)
        c[0].metric("Answer accuracy (exact names)", f"{e['lookup']['exact']['answer_accuracy']:.0%}")
        c[1].metric("Answer accuracy (typos)", f"{e['lookup']['noisy']['answer_accuracy']:.0%}")
        c[2].metric("Out-of-scope questions declined", f"{e['guardrail']['refusal_recall']:.0%}")
        c[3].metric("Numbers grounded in evidence", f"{e['grounding']['mean_grounded_rate']:.0%}")
        st.caption(f"{e['lookup']['exact']['n']} auto-generated lookup questions, {e['compare']['n']} comparisons "
                   f"(correct {e['compare']['both_resolved_and_leader_correct']:.0%}), "
                   f"{e['guardrail']['out_of_scope_prompts']} out-of-scope and {e['guardrail']['in_scope_prompts']} "
                   f"in-scope prompts (false refusals {e['guardrail']['false_refusal_rate']:.0%}).")

# ---------------------------------------------------------------- About
with tab_about:
    st.markdown("""
**Data:** U.S. Department of Labor, OFLC LCA disclosure data (H-1B only), fiscal years in the dataset.

**How it works**
1. Clean the filings and merge different spellings of the same employer.
2. For each employer and year, build features from earlier years only: past filing counts, trend, consistency,
   wage, wage level, main occupation group and main worksite state.
3. Compare a naive baseline with Logistic Regression, Random Forest and XGBoost on the latest year.
4. Use the best model to score the next fiscal year.
5. The research assistant works out the question type (lookup, comparison, trend, top employers or
   out of scope), finds the employer with typo-tolerant matching, pulls the facts from the tables as numbered
   evidence, and writes the answer from that evidence only. Optional AI wording is grounding-checked.
6. Guardrails: questions about visa approval, the lottery, green cards or legal advice are declined.

**Limits**
- An LCA is not an approved petition or a lottery win. It shows that an employer started the H-1B process.
- Name matching is rule-based, so a few employers may still be split or wrongly merged.
- Policy changes (fees, lottery rules) are not in the history and can change filing behaviour.
- New employers with no past filings cannot be scored.
""")
