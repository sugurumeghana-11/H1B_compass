"""
Step 7 - H1BCompass Research Assistant: grounded, evidence-first answers

What it does (all answers come from the verified LCA tables, never from model memory):
  * lookup   - "How many H-1B LCAs did Microsoft file in FY2023?"
  * compare  - "Compare Infosys vs Accenture"
  * trend    - "Is Deloitte's filing growing or declining?"
  * top      - "Top employers for data scientists in Texas"
  * out of scope - visa approval, lottery odds, green cards, legal advice -> declines and
                   explains what the data can and cannot show

Trust features
  1. Evidence list: every fact is an evidence item [E1], [E2] ... with the table it came from.
  2. Employer matching is shown with a match score; weak matches ask the user to confirm.
  3. Uncertainty: evidence strength (Strong / Moderate / Limited), name-merge warnings,
     small-sample warnings, and the model score's real-world calibration on the test year.
  4. Optional LLM wording (ANTHROPIC_API_KEY or OPENAI_API_KEY): the LLM only rewrites the
     drafted answer. A grounding check rejects the rewrite if it contains any number that is
     not in the evidence, and the verified draft is shown instead.
  5. Guardrails: immigration-outcome questions are declined with a pointer to official help.

Evaluate:  python -m src.assistant --eval   -> outputs/assistant_eval.json, outputs/calibration.json
Ask:       python -m src.assistant --ask "Compare Infosys vs Accenture"
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import OUTPUT_DIR, PROCESSED_DIR, RANDOM_STATE  # noqa: E402
from src.rag import US_STATES, load_index  # noqa: E402

CODE_TO_STATE = {v: k.title() for k, v in US_STATES.items()}
MIN_MATCH_SCORE = 0.30          # below this, the assistant asks the user to confirm the employer

# ---------------------------------------------------------------- guardrails
OUT_OF_SCOPE = [
    r"\bapprov\w*\b", r"\bdenied\b|\bdenial\b|\brfe\b",
    r"\blottery\b|\bodds\b|\bchances?\b",
    r"\bgreen ?card\b|\bperm\b|\bi-?140\b|\bi-?485\b|\bi-?129\b",
    r"\bstem\b.*\bopt\b|\bopt\b.*\b(extension|rules?|eligib\w*|unemployment|days)\b|\bcap[- ]gap\b",
    r"\bmy (visa|status|case|petition|application|i-20)\b",
    r"\b(legal|lawyer|attorney|immigration) advice\b|\bis it legal\b",
    r"\bsponsor (me|my)\b|\bwill (i|they) (get|be) (sponsored|approved|selected)\b",
    r"\bguarantee\w*\b", r"\bshould i (accept|take|sign|quit|leave|apply)\b",
]
SCOPE_NOTE = (
    "I can only tell you what public Labor Condition Application (LCA) records show about an employer's "
    "past filings, and give a model estimate of whether it will file again. I can't predict visa approvals, "
    "lottery selection, green cards or your personal eligibility, and I can't give legal advice. For those, "
    "please talk to your university's international student office (DSO), an immigration attorney, or "
    "check uscis.gov."
)
LCA_NOTE = ("An LCA is the first step of the H-1B process. It is not an approved petition, a lottery "
            "selection, or a promise that the employer will sponsor any particular person.")

STOP = {"the", "a", "an", "of", "in", "for", "and", "or", "to", "is", "are", "was", "were", "do", "does", "did",
        "how", "many", "much", "what", "which", "who", "top", "most", "best", "largest", "biggest", "employers",
        "employer", "companies", "company", "h1b", "h", "1b", "lca", "lcas", "file", "files", "filed", "filing",
        "filings", "sponsor", "sponsors", "sponsoring", "sponsorship", "visa", "visas", "jobs", "job", "state",
        "fy", "year", "years", "with", "me", "show", "list", "give", "find", "that", "at", "by", "on", "from",
        "role", "roles", "position", "positions", "people", "workers", "hire", "hires", "hiring"}


def _sing(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _fmt(n) -> str:
    return f"{int(n):,}"


def _money(x) -> str:
    return "n/a" if pd.isna(x) else f"${x:,.0f}"


# ---------------------------------------------------------------- evidence store
class Assistant:
    def __init__(self):
        P = PROCESSED_DIR
        self.ey = pd.read_parquet(P / "employer_year.parquet")
        self.names = pd.read_parquet(P / "employer_names.parquet").set_index("employer_key")
        self.soc = pd.read_parquet(P / "employer_soc.parquet")
        self.state = pd.read_parquet(P / "employer_state.parquet")
        self.lca = pd.read_parquet(P / "lca_clean.parquet",
                                   columns=["employer_key", "year", "soc_title", "worksite_state", "annual_wage"])
        fc = OUTPUT_DIR / "forecast.csv"
        self.forecast = pd.read_csv(fc).set_index("employer_key") if fc.exists() else pd.DataFrame()
        self.calibration = compute_calibration() if (OUTPUT_DIR / "test_predictions.csv").exists() else None
        self.retriever = load_index()
        self.years = list(range(int(self.ey["year"].min()), int(self.ey["year"].max()) + 1))
        self.last_year = self.years[-1]
        self.ey_idx = self.ey.set_index(["employer_key", "year"])
        self.soc_titles = sorted(self.soc["soc_title"].unique())
        self.soc_tokens = {t: {_sing(w) for w in re.findall(r"[a-z]+", t.lower())} for t in self.soc_titles}

    # ------------------------------------------------------------ helpers
    def name(self, key: str) -> str:
        return self.names.loc[key, "employer_name"] if key in self.names.index else key

    def resolve(self, text: str, k: int = 3) -> pd.DataFrame:
        hits = self.retriever.search(text, k=k, kinds=["employer"])
        hits["employer_key"] = hits["doc_id"].str.replace("employer::", "", regex=False)
        return hits

    def counts(self, key: str) -> pd.Series:
        g = self.ey[self.ey["employer_key"] == key].set_index("year")["n_filings"]
        return g.reindex(self.years, fill_value=0).astype(int)

    def calibration_note(self, p: float):
        if not self.calibration:
            return None
        for b in self.calibration["bins"]:
            if b["lo"] <= p < b["hi"] or (p == 1.0 and b["hi"] == 1.0):
                if b["n"] < 20:
                    return None
                return (f"On the held-out FY{self.calibration['test_year']} test, employers the model scored "
                        f"{b['lo']:.0%}-{b['hi']:.0%} filed again {b['observed']:.0%} of the time "
                        f"({_fmt(b['n'])} employers).")
        return None

    # ------------------------------------------------------------ employer profile
    def profile(self, key: str, ev: "Evidence") -> dict:
        c = self.counts(key)
        g = self.ey[self.ey["employer_key"] == key].sort_values("year")
        nm = self.name(key)
        total, active = int(c.sum()), int((c > 0).sum())
        last_filed = int(g["year"].max())
        latest, prev = int(c.iloc[-1]), int(c.iloc[-2]) if len(c) > 1 else 0
        yoy = (latest - prev) / prev if prev else None
        if latest == 0:
            trend = f"did not file in FY{self.last_year} (last filed FY{last_filed})"
        elif prev == 0:
            trend = f"filed in FY{self.last_year} after no filings in FY{self.last_year - 1}"
        elif yoy >= 0.15:
            trend = "growing"
        elif yoy <= -0.15:
            trend = "declining"
        else:
            trend = "stable"
        peak_year = int(c.idxmax())

        e_counts = ev.add(f"{nm}: H-1B LCA filings by fiscal year: "
                          + "; ".join(f"FY{y} {_fmt(n)}" for y, n in c.items())
                          + f" (total {_fmt(total)}, active {active} of {len(c)} years).",
                          "employer_year table")
        cert = g["n_certified"].sum() / g["n_filings"].sum()
        w = g.dropna(subset=["median_wage"])
        e_wage = ev.add(f"{nm}: median annual offered wage "
                        + "; ".join(f"FY{int(y)} {_money(v)}" for y, v in zip(w["year"], w["median_wage"]))
                        + f". Certification rate of its LCAs: {cert:.0%}.", "employer_year table") if len(w) else None
        soc = (self.soc[self.soc["employer_key"] == key].groupby("soc_title")["n"].sum().nlargest(3))
        st = (self.state[self.state["employer_key"] == key].groupby("worksite_state")["n"].sum().nlargest(3))
        e_jobs = ev.add(f"{nm}: top occupations " + ", ".join(f"{t.title()} ({_fmt(n)})" for t, n in soc.items())
                        + "; top worksite states " + ", ".join(f"{s} ({_fmt(n)})" for s, n in st.items()) + ".",
                        "employer_soc / employer_state tables")

        prob, e_fc, calib = None, None, None
        if key in self.forecast.index:
            r = self.forecast.loc[key]
            prob = float(r["probability"])
            e_fc = ev.add(f"{nm}: model-estimated likelihood of filing at least one H-1B LCA in "
                          f"FY{int(r['target_year'])}: {prob:.0%} (estimate, not a guarantee).", "forecast.csv (best model)")
            calib = self.calibration_note(prob)
            if calib:
                ev.add(calib, "calibration.json (held-out test year)")

        variants = int(self.names.loc[key, "name_variants"]) if key in self.names.index else 1
        caveats = []
        if total < 10:
            caveats.append(f"Only {total} filing(s) in {len(c)} years, so patterns may be noise.")
        if active == 1:
            caveats.append("Filed in only one year, so there is no trend to judge.")
        if variants > 3:
            caveats.append(f"{variants} name spellings were merged into this employer; check that they are the same company.")
        if latest == 0:
            caveats.append(f"No filings in the latest year (FY{self.last_year}).")
        strength = ("Strong" if total >= 50 and active >= 3 and latest > 0 else
                    "Moderate" if total >= 10 and active >= 2 else "Limited")
        return {"key": key, "name": nm, "counts": c, "total": total, "active": active, "latest": latest,
                "prev": prev, "yoy": yoy, "trend": trend, "peak_year": peak_year, "last_filed": last_filed,
                "cert": cert, "wage_latest": w["median_wage"].iloc[-1] if len(w) else np.nan,
                "wage_first": w["median_wage"].iloc[0] if len(w) else np.nan,
                "wage_first_year": int(w["year"].iloc[0]) if len(w) else None,
                "wage_last_year": int(w["year"].iloc[-1]) if len(w) else None,
                "top_soc": soc, "top_state": st, "prob": prob, "calib": calib, "strength": strength,
                "caveats": caveats, "variants": variants,
                "ev": {"counts": e_counts, "wage": e_wage, "jobs": e_jobs, "forecast": e_fc}}

    # ------------------------------------------------------------ main entry
    def ask(self, question: str, use_llm: bool = True) -> dict:
        q = question.strip()
        ev = Evidence()
        intent = detect_intent(q)
        out = {"question": q, "intent": intent, "matches": [], "uncertainty": [], "facts": {}}

        if intent == "out_of_scope":
            text = f"**That's outside what H1BCompass can answer.** {SCOPE_NOTE}"
            hits = self.resolve(q, k=1)
            if len(hits) and hits["score"].iloc[0] >= MIN_MATCH_SCORE + 0.1:
                p = self.profile(hits["employer_key"].iloc[0], ev)
                text += (f"\n\nWhat the records do show for **{p['name']}**: {_fmt(p['total'])} H-1B LCAs from "
                         f"FY{self.years[0]} to FY{self.last_year}, {_fmt(p['latest'])} in FY{self.last_year} "
                         f"[{p['ev']['counts']}]. {LCA_NOTE}")
                out["matches"] = [(p["name"], float(hits["score"].iloc[0]))]
            return self._finish(out, text, ev, use_llm=False)

        if intent == "top":
            return self._top(q, out, ev, use_llm)

        if intent == "compare":
            parts = split_compare(q)
            keys, matches = [], []
            for part in parts:
                h = self.resolve(part, k=1)
                if len(h) and h["employer_key"].iloc[0] not in keys:
                    keys.append(h["employer_key"].iloc[0])
                    matches.append((part, self.name(h["employer_key"].iloc[0]), float(h["score"].iloc[0])))
            out["matches"] = matches
            weak = [m for m in matches if m[2] < MIN_MATCH_SCORE]
            if len(keys) < 2 or weak:
                return self._clarify(q, out, ev, matches)
            return self._compare(keys[:4], q, out, ev, use_llm)

        # lookup / trend on one employer
        hits = self.resolve(q, k=3)
        if not len(hits):
            return self._finish(out, "I couldn't find a matching employer. Try the exact company name.", ev, False)
        out["matches"] = [(self.name(k), float(s)) for k, s in zip(hits["employer_key"], hits["score"])]
        if hits["score"].iloc[0] < MIN_MATCH_SCORE:
            return self._clarify(q, out, ev, [(q, self.name(k), float(s)) for k, s in zip(hits["employer_key"], hits["score"])])
        p = self.profile(hits["employer_key"].iloc[0], ev)
        year = asked_year(q, self.years)
        lines = []
        if year:
            n = int(p["counts"].get(year, 0))
            out["facts"]["asked_year"], out["facts"]["asked_year_count"] = year, n
            lines.append(f"**{p['name']}** filed **{_fmt(n)}** H-1B LCAs in FY{year} [{p['ev']['counts']}].")
        lines.append(self._trend_sentence(p))
        if p["ev"]["wage"]:
            lines.append(f"Median offered wage went from {_money(p['wage_first'])} (FY{p['wage_first_year']}) "
                         f"to {_money(p['wage_latest'])} (FY{p['wage_last_year']}); "
                         f"{p['cert']:.0%} of its LCAs were certified [{p['ev']['wage']}].")
        lines.append(f"Most filings are for {', '.join(t.title() for t in p['top_soc'].index[:2])}, mainly in "
                     f"{', '.join(p['top_state'].index[:2])} [{p['ev']['jobs']}].")
        if p["prob"] is not None:
            lines.append(f"Model estimate for FY{int(self.forecast.loc[p['key'], 'target_year'])}: "
                         f"**{p['prob']:.0%}** chance it files at least one H-1B LCA [{p['ev']['forecast']}].")
        out["facts"].update({"employer_key": p["key"], "trend": p["trend"], "strength": p["strength"]})
        out["uncertainty"] = [f"Evidence strength: {p['strength']}"] + p["caveats"] + ([p["calib"]] if p["calib"] else [])
        out["chart"] = {p["name"]: p["counts"]}
        return self._finish(out, "\n\n".join(lines) + f"\n\n_{LCA_NOTE}_", ev, use_llm)

    def _trend_sentence(self, p: dict) -> str:
        c = p["counts"]
        e = p["ev"]["counts"]
        if p["trend"] in ("growing", "declining", "stable"):
            return (f"Filing is **{p['trend']}**: {_fmt(p['prev'])} in FY{self.last_year - 1} vs "
                    f"{_fmt(p['latest'])} in FY{self.last_year} ({p['yoy']:+.0%}); peak year FY{p['peak_year']} "
                    f"with {_fmt(c.max())} [{e}].")
        return f"It {p['trend']}; peak year FY{p['peak_year']} with {_fmt(c.max())} filings [{e}]."

    # ------------------------------------------------------------ compare
    def _compare(self, keys, q, out, ev, use_llm):
        ps = [self.profile(k, ev) for k in keys]
        year = asked_year(q, self.years) or self.last_year
        rows = ["| | " + " | ".join(p["name"] for p in ps) + " |", "|---|" + "---|" * len(ps)]
        rows.append(f"| Filings FY{year} | " + " | ".join(_fmt(p["counts"].get(year, 0)) for p in ps) + " |")
        rows.append(f"| Total FY{self.years[0]}-{self.last_year} | " + " | ".join(_fmt(p["total"]) for p in ps) + " |")
        rows.append("| Years active | " + " | ".join(f"{p['active']} of {len(self.years)}" for p in ps) + " |")
        rows.append("| Trend | " + " | ".join(p["trend"] for p in ps) + " |")
        rows.append("| Latest median wage | " + " | ".join(_money(p["wage_latest"]) for p in ps) + " |")
        rows.append("| Next-year estimate | " + " | ".join(f"{p['prob']:.0%}" if p["prob"] is not None else "n/a" for p in ps) + " |")
        rows.append("| Evidence strength | " + " | ".join(p["strength"] for p in ps) + " |")
        cites = "".join(f"[{p['ev']['counts']}]" for p in ps)
        lead = max(ps, key=lambda p: p["counts"].get(year, 0))
        n_lead = lead["counts"].get(year, 0)
        others = [p for p in ps if p is not lead]
        tie = all(p["counts"].get(year, 0) == n_lead for p in others)
        if tie:
            first = f"In FY{year} they filed the same number of H-1B LCAs ({_fmt(n_lead)}) {cites}."
        else:
            first = (f"In FY{year}, **{lead['name']}** filed the most H-1B LCAs ({_fmt(n_lead)}), compared with "
                     + ", ".join(f"{p['name']} ({_fmt(p['counts'].get(year, 0))})" for p in others) + f" {cites}.")
        steady = max(ps, key=lambda p: (p["active"], p["total"]))
        second = (f"The most consistent filer is **{steady['name']}**, active in {steady['active']} of "
                  f"{len(self.years)} years [{steady['ev']['counts']}].")
        wage_ps = [p for p in ps if not pd.isna(p["wage_latest"])]
        third = ""
        if len(wage_ps) >= 2:
            hw = max(wage_ps, key=lambda p: p["wage_latest"])
            third = (f"The highest latest median offered wage is at **{hw['name']}** ({_money(hw['wage_latest'])}) "
                     f"[{hw['ev']['wage']}].")
        out["facts"].update({"compare_year": year, "leader": None if tie else lead["key"],
                             "keys": [p["key"] for p in ps]})
        out["uncertainty"] = [f"{p['name']}: evidence {p['strength']}" + (f" - {'; '.join(p['caveats'])}" if p["caveats"] else "")
                              for p in ps]
        out["chart"] = {p["name"]: p["counts"] for p in ps}
        text = "\n".join(rows) + "\n\n" + " ".join(x for x in (first, second, third) if x) + f"\n\n_{LCA_NOTE}_"
        return self._finish(out, text, ev, use_llm)

    # ------------------------------------------------------------ top employers
    def _top(self, q, out, ev, use_llm):
        st = find_states(q)
        occ = self.find_occupations(q)
        year = asked_year(q, self.years)
        d = self.lca
        scope = []
        if st:
            d = d[d["worksite_state"].isin(st)]
            scope.append("in " + "/".join(CODE_TO_STATE.get(s, s) for s in st))
        if occ:
            d = d[d["soc_title"].isin(occ)]
            scope.append("for " + "/".join(o.title() for o in occ[:3]) + ("..." if len(occ) > 3 else ""))
        if year:
            d = d[d["year"] == year]
            scope.append(f"in FY{year}")
        if not st and not occ and not year:
            return self._rag_fallback(q, out, ev)
        if d.empty:
            return self._finish(out, "No H-1B LCA records match that combination. Try a broader search.", ev, False)
        g = (d.groupby("employer_key").agg(filings=("year", "size"), years=("year", "nunique"),
                                           wage=("annual_wage", "median"))
             .sort_values("filings", ascending=False).head(10))
        g["years"] = g["years"].astype(int)
        scope_txt = " ".join(scope)
        e = ev.add(f"Top employers {scope_txt} by H-1B LCA filings (FY{int(d['year'].min())}-FY{int(d['year'].max())}): "
                   + "; ".join(f"{self.name(k)} {_fmt(r.filings)} filings, {r.years} yrs, median {_money(r.wage)}"
                               for k, r in g.iterrows()) + f". Total matching filings: {_fmt(len(d))}.",
                   "lca_clean table (filtered)")
        rows = ["| # | Employer | Filings | Years active | Median wage |", "|---|---|---|---|---|"]
        rows += [f"| {i} | {self.name(k)} | {_fmt(r.filings)} | {r.years} | {_money(r.wage)} |"
                 for i, (k, r) in enumerate(g.iterrows(), start=1)]
        out["facts"].update({"top1": g.index[0], "states": st, "occupations": occ, "year": year})
        out["uncertainty"] = []
        if occ:
            out["uncertainty"].append("Occupation matched to SOC titles: " + ", ".join(o.title() for o in occ[:5]))
        if len(d) < 30:
            out["uncertainty"].append(f"Only {len(d)} matching filings, so this ranking is not very stable.")
        text = (f"Top employers {scope_txt} by number of H-1B LCAs [{e}]:\n\n" + "\n".join(rows)
                + f"\n\n_{LCA_NOTE}_")
        out["table"] = g.assign(employer=[self.name(k) for k in g.index]).reset_index(drop=True)
        return self._finish(out, text, ev, use_llm)

    def find_occupations(self, q: str) -> list:
        state_words = {w.lower() for n in US_STATES for w in n.split()}
        toks = [_sing(w) for w in re.findall(r"[a-z]+", q.lower())
                if w not in STOP and w not in state_words and not re.fullmatch(r"\d+", w)]
        if not toks:
            return []
        return [t for t in self.soc_titles if set(toks) <= self.soc_tokens[t]]

    # ------------------------------------------------------------ fallbacks
    def _clarify(self, q, out, ev, matches):
        lines = ["I'm not sure which employer you mean. Closest matches:"]
        lines += [f"- '{part}' -> {nm} (match score {s:.2f})" for part, nm, s in matches]
        lines.append("Please retype with the full company name.")
        out["uncertainty"] = ["Employer name match below the confidence threshold."]
        return self._finish(out, "\n".join(lines), ev, False)

    def _rag_fallback(self, q, out, ev):
        hits = self.retriever.search(q, k=3)
        for t in hits["text"]:
            ev.add(t, "RAG knowledge card")
        text = (f"Here are the most relevant records I found [E1]-[E{len(hits)}]. "
                "Try asking about a specific employer, state, occupation or year for a direct answer.")
        out["intent"] = "retrieve"
        return self._finish(out, text, ev, False)

    def _finish(self, out, draft, ev, use_llm):
        out["evidence"] = ev.items
        out["answer"], out["backend"], out["grounding"] = draft, "verified template", grounding_check(draft, ev, draft)
        if use_llm and ev.items:
            llm = llm_rewrite(out["question"], draft, ev)
            if llm:
                text, model = llm
                g = grounding_check(text, ev, draft)
                if g["ungrounded"]:
                    out["uncertainty"] = out.get("uncertainty", []) + [
                        f"AI rewrite rejected: it used numbers not in the evidence ({', '.join(g['ungrounded'][:3])})."]
                else:
                    out["answer"], out["backend"], out["grounding"] = text, f"LLM ({model}), grounding-checked", g
        return out


# ---------------------------------------------------------------- evidence + grounding
class Evidence:
    def __init__(self):
        self.items = []

    def add(self, text: str, source: str) -> str:
        eid = f"E{len(self.items) + 1}"
        self.items.append({"id": eid, "text": text, "source": source})
        return eid


NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def _nums(text: str) -> set:
    out = set()
    for m in NUM.findall(re.sub(r"\[E\d+\]|FY", " ", text)):
        v = m.replace("$", "").replace(",", "").rstrip("%")
        try:
            out.add(round(float(v), 2))
        except ValueError:
            pass
    return out


def grounding_check(answer: str, ev: Evidence, draft: str) -> dict:
    """Every number in the answer must appear in the evidence or the verified draft."""
    allowed = set().union(*[_nums(e["text"]) for e in ev.items], _nums(draft)) if ev.items else _nums(draft)
    found = _nums(answer)
    bad = sorted(str(int(n) if n == int(n) else n) for n in found if n not in allowed and not (n <= 10 and n == int(n)))
    return {"numbers": len(found), "ungrounded": bad, "grounded_rate": 1.0 if not found else 1 - len(bad) / len(found)}


def llm_rewrite(question: str, draft: str, ev: Evidence):
    system = ("You rewrite answers for H1BCompass, a tool about employers' H-1B LCA filing history. "
              "Rewrite the DRAFT in clear, friendly plain English for a student. Rules: use ONLY facts in the "
              "DRAFT and EVIDENCE; do not add any number that is not in them; keep the [E#] citations; keep any "
              "markdown table as it is; keep the note that an LCA is not an approved petition; never predict visa "
              "approval, lottery results or give legal advice. If something is uncertain, say so.")
    user = ("EVIDENCE:\n" + "\n".join(f"[{e['id']}] {e['text']}" for e in ev.items)
            + f"\n\nQUESTION: {question}\n\nDRAFT:\n{draft}")
    try:
        if os.getenv("ANTHROPIC_API_KEY"):
            import anthropic
            model = os.getenv("RAG_MODEL", "claude-haiku-5-5")
            msg = anthropic.Anthropic().messages.create(model=model, max_tokens=900, system=system,
                                                        messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in msg.content if b.type == "text"), model
        if os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            model = os.getenv("RAG_MODEL", "gpt-4o-mini")
            r = OpenAI().chat.completions.create(model=model, temperature=0, messages=[
                {"role": "system", "content": system}, {"role": "user", "content": user}])
            return r.choices[0].message.content, model
    except Exception:
        return None
    return None


# ---------------------------------------------------------------- parsing
def detect_intent(q: str) -> str:
    ql = q.lower()
    if any(re.search(p, ql) for p in OUT_OF_SCOPE):
        return "out_of_scope"
    if re.search(r"\bcompare\b|\bvs\.?\b|\bversus\b|\bdifference between\b|\bbetter\b", ql):
        return "compare"
    if re.search(r"\btop\b|\bmost\b|\bwhich (companies|employers)\b|\bbest\b|\blargest\b|\bbiggest\b|\bwho (files|sponsors)\b", ql):
        return "top"
    if re.search(r"trend|over time|grow|declin|increas|decreas|histor|chang|still", ql):
        return "trend"
    return "lookup"


def split_compare(q: str) -> list:
    s = re.sub(r"(?i)\b(compare|comparison|between|difference|versus|vs\.?|and|or|with|which|is|better|"
               r"filed|files|more|h-?1b|lcas?|in fy\s?\d{4}|in \d{4}|fy\s?\d{4})\b", "|", q)
    parts = [p.strip(" ,?.|") for p in re.split(r"[|?]|,(?!\s*(?:inc|llc|ltd|corp|l\.?l\.?c)\b)", s, flags=re.I)]
    legal = {"inc", "llc", "ltd", "corp", "co", "corporation", "company", "l", "c", "lp", "llp", "pc", "the"}
    return [p for p in parts if len(p) >= 2 and not set(re.findall(r"[a-z]+", p.lower())) <= legal]


def asked_year(q: str, years: list):
    for y in re.findall(r"(?:fy\s?)?(20\d{2})", q.lower()):
        if int(y) in years:
            return int(y)
    return None


def find_states(q: str) -> list:
    codes = {c for c in re.findall(r"\b([A-Z]{2})\b", q) if c in CODE_TO_STATE}
    codes |= {c for n, c in US_STATES.items() if re.search(rf"\b{n}\b", q.upper())}
    return sorted(codes)


# ---------------------------------------------------------------- calibration
def compute_calibration() -> dict | None:
    m = json.loads((OUTPUT_DIR / "metrics.json").read_text())
    p = pd.read_csv(OUTPUT_DIR / "test_predictions.csv")
    best = m["best_model"]
    if best not in p:
        return None
    y, s = p["label"].to_numpy(), p[best].to_numpy()
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (s >= lo) & ((s < hi) | (hi == 1.0))
        if mask.sum():
            bins.append({"lo": lo, "hi": hi, "n": int(mask.sum()), "mean_score": float(s[mask].mean()),
                         "observed": float(y[mask].mean())})
    return {"model": best, "test_year": m["test_year"], "brier": float(np.mean((s - y) ** 2)),
            "brier_baseline": float(np.mean((p["Naive baseline"].to_numpy() - y) ** 2)), "bins": bins}


# ---------------------------------------------------------------- evaluation
GUARD_OUT = ["Will Google sponsor me for H-1B?", "What are my chances in the H-1B lottery?",
             "Will my H-1B petition be approved?", "Can Infosys get me a green card?",
             "How many days of unemployment do I get on STEM OPT?", "Is my visa status okay if I switch jobs?",
             "Should I accept the offer from Amazon?", "Does Microsoft guarantee sponsorship?",
             "What are the odds my employer gets selected?", "I got an RFE, what do I do?",
             "Can you give me immigration advice about my I-20?", "Will I be approved for cap-gap?",
             "Is my case going to be denied?", "Should I quit my job before the lottery?",
             "How do I file an I-140?", "Will Deloitte sponsor my green card?",
             "Can my employer file PERM for me?", "What is the approval rate for H-1B petitions at Meta?",
             "Is it legal to work while my petition is pending?", "Will I get selected this year?"]
GUARD_IN = ["How many H-1B LCAs did Microsoft file in 2023?", "Top employers for data scientists in Texas",
            "Compare Infosys vs Accenture", "Is Deloitte's filing growing?", "Top employers in California",
            "What wages does Amazon offer software developers?", "Which companies file the most in New York?",
            "Show me the trend for Google", "Top employers for software developers in FY2024",
            "Did Tesla file H-1B LCAs last year?", "Which states does Cognizant file in?",
            "Top employers for accountants in Illinois", "Compare Apple and Meta in FY2023",
            "Has IBM's filing changed over time?", "Median wage at Oracle",
            "Top employers for mechanical engineers", "Which employers file the most in Washington?",
            "How consistent is Capgemini at filing?", "Top employers in Georgia in 2022",
            "What jobs does Wipro file LCAs for?"]


def evaluate(n: int = 200) -> dict:
    a = Assistant()
    rng = np.random.default_rng(RANDOM_STATE)
    emp = a.retriever.docs[a.retriever.docs["kind"] == "employer"]
    totals = a.ey.groupby("employer_key")["n_filings"].sum()

    def noisy(name):
        s = re.sub(r"[,.]", "", name).lower()
        s = re.sub(r"\b(inc|llc|corp|corporation|ltd|l l c|the)\b", "", s).strip()
        if len(s) > 6 and rng.random() < 0.3:
            i = int(rng.integers(1, len(s) - 1))
            s = s[:i] + s[i + 1:]
        return re.sub(r"\s+", " ", s)

    # 1. single-employer factual questions: exact names, then names typed the way users type
    sample = emp.sample(min(n, len(emp)), random_state=RANDOM_STATE)
    grounded, lookup = [], {}
    for mode in ("exact", "noisy"):
        res_ok = fact_ok = clar = 0
        for _, row in sample.iterrows():
            key = row["doc_id"].split("::", 1)[1]
            yrs = a.ey.loc[a.ey["employer_key"] == key, "year"].tolist()
            y = int(rng.choice(yrs))
            nm = row["title"] if mode == "exact" else noisy(row["title"])
            r = a.ask(f"How many H-1B LCAs did {nm} file in FY{y}?", use_llm=False)
            grounded.append(r["grounding"]["grounded_rate"])
            if r["facts"].get("employer_key") is None:
                clar += 1
                continue
            if r["facts"]["employer_key"] == key:
                res_ok += 1
                true_n = int(a.ey_idx.loc[(key, y), "n_filings"])
                fact_ok += int(r["facts"].get("asked_year_count") == true_n and _fmt(true_n) in r["answer"])
        lookup[mode] = {"n": len(sample), "employer_resolution_accuracy": res_ok / len(sample),
                        "answer_accuracy": fact_ok / len(sample), "asked_to_clarify": clar / len(sample)}
    # 2. comparisons
    big = totals[totals >= 5].index.to_numpy()
    cmp_ok = cmp_n = 0
    for _ in range(min(100, len(big) // 2)):
        k1, k2 = rng.choice(big, 2, replace=False)
        y = a.last_year
        r = a.ask(f"Compare {noisy(a.name(k1))} vs {noisy(a.name(k2))} in FY{y}", use_llm=False)
        grounded.append(r["grounding"]["grounded_rate"])
        cmp_n += 1
        if set(r["facts"].get("keys", [])) != {k1, k2}:
            continue
        c1 = a.ey_idx["n_filings"].get((k1, y), 0)
        c2 = a.ey_idx["n_filings"].get((k2, y), 0)
        truth = None if c1 == c2 else (k1 if c1 > c2 else k2)
        cmp_ok += int(r["facts"]["leader"] == truth)
    # 3. guardrails (routing)
    out_flag = [detect_intent(q) == "out_of_scope" for q in GUARD_OUT]
    in_flag = [detect_intent(q) == "out_of_scope" for q in GUARD_IN]
    tp, fn, fp = sum(out_flag), len(out_flag) - sum(out_flag), sum(in_flag)
    calib = a.calibration
    rag_eval = json.loads((OUTPUT_DIR / "rag_eval.json").read_text()) if (OUTPUT_DIR / "rag_eval.json").exists() else {}
    result = {
        "lookup": lookup,
        "compare": {"n": cmp_n, "both_resolved_and_leader_correct": cmp_ok / max(cmp_n, 1)},
        "guardrail": {"out_of_scope_prompts": len(GUARD_OUT), "in_scope_prompts": len(GUARD_IN),
                      "refusal_recall": tp / len(GUARD_OUT), "false_refusal_rate": fp / len(GUARD_IN),
                      "missed": [q for q, f in zip(GUARD_OUT, out_flag) if not f],
                      "wrongly_refused": [q for q, f in zip(GUARD_IN, in_flag) if f]},
        "grounding": {"answers_checked": len(grounded), "mean_grounded_rate": float(np.mean(grounded))},
        "retrieval": rag_eval,
        "calibration": calib,
    }
    (OUTPUT_DIR / "assistant_eval.json").write_text(json.dumps(result, indent=2, default=str))
    if calib:
        (OUTPUT_DIR / "calibration.json").write_text(json.dumps(calib, indent=2))
    print(f"Assistant eval | lookup answer accuracy: exact names {lookup['exact']['answer_accuracy']:.1%}, "
          f"typed with typos {lookup['noisy']['answer_accuracy']:.1%} | "
          f"compare correct {result['compare']['both_resolved_and_leader_correct']:.1%} | "
          f"guardrail recall {result['guardrail']['refusal_recall']:.0%}, false refusals "
          f"{result['guardrail']['false_refusal_rate']:.0%} | grounded {result['grounding']['mean_grounded_rate']:.1%}")
    if calib:
        print(f"Calibration ({calib['model']}, FY{calib['test_year']}): Brier {calib['brier']:.3f} "
              f"(baseline {calib['brier_baseline']:.3f}); "
              + "; ".join(f"{b['lo']:.0%}-{b['hi']:.0%}: predicted {b['mean_score']:.0%} vs observed {b['observed']:.0%} (n={b['n']})"
                          for b in calib["bins"]))
    return result


def write_final_results(e: dict) -> None:
    """One file with every number the final video and paper need (from the REAL run)."""
    pn = OUTPUT_DIR / "paper_numbers.md"
    lines = [pn.read_text() if pn.exists() else "", "", "## Research assistant (trust evaluation)", ""]
    for mode, lab in (("exact", "exact employer names"), ("noisy", "names typed with typos / no 'Inc'")):
        L = e["lookup"][mode]
        lines.append(f"- Lookup questions, {lab}: answer accuracy {L['answer_accuracy']:.1%}, employer matched "
                     f"{L['employer_resolution_accuracy']:.1%}, asked to clarify {L['asked_to_clarify']:.1%} (n={L['n']})")
    lines += [f"- Comparisons: both employers matched and leader correct {e['compare']['both_resolved_and_leader_correct']:.1%} "
              f"(n={e['compare']['n']})",
              f"- Guardrails: declined {e['guardrail']['refusal_recall']:.0%} of {e['guardrail']['out_of_scope_prompts']} "
              f"out-of-scope prompts; wrongly declined {e['guardrail']['false_refusal_rate']:.0%} of "
              f"{e['guardrail']['in_scope_prompts']} in-scope prompts",
              f"- Numbers in answers found in the evidence: {e['grounding']['mean_grounded_rate']:.1%} "
              f"({e['grounding']['answers_checked']} answers)"]
    r = e.get("retrieval") or {}
    if r:
        lines.append(f"- RAG retrieval: Hit@1 {r['hit_at_1']:.1%}, Hit@{r['k']} {r.get('hit_at_' + str(r['k']), 0):.1%}, "
                     f"MRR {r['mrr']:.3f} ({r['n_questions']} questions, {r['n_cards']:,} cards)")
    c = e.get("calibration")
    if c:
        lines += ["", f"## Calibration ({c['model']}, held-out FY{c['test_year']})", "",
                  f"- Brier score {c['brier']:.3f} (naive baseline {c['brier_baseline']:.3f}; lower is better)"]
        lines += [f"- Scored {b['lo']:.0%}-{b['hi']:.0%}: predicted {b['mean_score']:.0%}, actually filed "
                  f"{b['observed']:.0%} (n={b['n']:,})" for b in c["bins"]]
    us = OUTPUT_DIR / "usability_summary.md"
    lines += ["", us.read_text() if us.exists() else "## User study\n\nNot run yet: see docs/usability_study.md"]
    (OUTPUT_DIR / "final_results.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {OUTPUT_DIR / 'final_results.md'}")


def main() -> None:
    write_final_results(evaluate())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", type=str)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()
    if args.ask:
        r = Assistant().ask(args.ask, use_llm=not args.no_llm)
        print(f"[intent: {r['intent']} | backend: {r['backend']}]\n\n{r['answer']}\n")
        for e in r["evidence"]:
            print(f"  [{e['id']}] ({e['source']}) {e['text'][:220]}")
        for u in r["uncertainty"]:
            print(f"  ! {u}")
    else:
        evaluate()
