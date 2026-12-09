"""
Step 5 - RAG assistant: Retrieval-Augmented Generation over the LCA records

1. Build a knowledge base of short text "cards" from the processed tables:
     - one card per employer (filings by year, wages, occupations, states, forecast score)
     - one card per fiscal year (totals, top employers, top states, top occupations)
     - one card per state and per occupation (top employers)
2. Retrieve: hybrid TF-IDF search (word n-grams + character n-grams, so misspelled or
   partial employer names still match) with an exact-name boost.
3. Generate: if ANTHROPIC_API_KEY or OPENAI_API_KEY is set, an LLM writes the answer using
   ONLY the retrieved cards and cites them as [1], [2] ... Without a key, the assistant
   answers extractively (returns the best matching cards), so it always works offline.
4. Evaluate: python -m src.rag --eval  -> outputs/rag_eval.json (retrieval Hit@1 / Hit@5 / MRR
   on auto-generated employer questions).

Build:  python -m src.rag            (also run by run_pipeline.py) -> outputs/rag_docs.parquet
Ask:    python -m src.rag --ask "How many H-1B LCAs did Microsoft file in 2023?"
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import OUTPUT_DIR, PROCESSED_DIR, RANDOM_STATE  # noqa: E402
from src.data_prep import normalize_employer  # noqa: E402

US_STATES = {"ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR", "CALIFORNIA": "CA",
             "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE", "DISTRICT OF COLUMBIA": "DC",
             "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID", "ILLINOIS": "IL",
             "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS", "KENTUCKY": "KY", "LOUISIANA": "LA",
             "MAINE": "ME", "MARYLAND": "MD", "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN",
             "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE", "NEVADA": "NV",
             "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
             "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK", "OREGON": "OR",
             "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI", "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD",
             "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA",
             "WASHINGTON": "WA", "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY", "PUERTO RICO": "PR"}

DOCS_PATH = OUTPUT_DIR / "rag_docs.parquet"

SYSTEM_PROMPT = (
    "You are H1BCompass, an assistant that answers questions about U.S. employers' H-1B Labor "
    "Condition Application (LCA) filings. Use ONLY the numbered context records. Cite every fact "
    "with its record number in square brackets, like [1]. If the records do not contain the answer, "
    "say you do not have that information. Keep answers short and factual. Remind the user, when "
    "relevant, that an LCA filing is not an approved petition or a promise of sponsorship, and that "
    "likelihood scores are model estimates, not guarantees."
)


# ------------------------------------------------------------------ knowledge base
def _money(x) -> str:
    return "n/a" if pd.isna(x) else f"${x:,.0f}"


def build_documents() -> pd.DataFrame:
    ey = pd.read_parquet(PROCESSED_DIR / "employer_year.parquet")
    names = pd.read_parquet(PROCESSED_DIR / "employer_names.parquet").set_index("employer_key")
    soc = pd.read_parquet(PROCESSED_DIR / "employer_soc.parquet")
    state = pd.read_parquet(PROCESSED_DIR / "employer_state.parquet")
    fc_path = OUTPUT_DIR / "forecast.csv"
    forecast = pd.read_csv(fc_path).set_index("employer_key") if fc_path.exists() else pd.DataFrame()
    first, last = int(ey["year"].min()), int(ey["year"].max())
    docs = []

    soc_tot = soc.groupby(["employer_key", "soc_title"])["n"].sum().reset_index()
    soc_top = (soc_tot.sort_values("n", ascending=False).groupby("employer_key")
               .head(5).groupby("employer_key")
               .apply(lambda g: ", ".join(f"{t.title()} ({n:,})" for t, n in zip(g.soc_title, g.n)),
                      include_groups=False))
    st_tot = state.groupby(["employer_key", "worksite_state"])["n"].sum().reset_index()
    st_top = (st_tot.sort_values("n", ascending=False).groupby("employer_key")
              .head(5).groupby("employer_key")
              .apply(lambda g: ", ".join(f"{s} ({n:,})" for s, n in zip(g.worksite_state, g.n)),
                     include_groups=False))

    # 1. employer cards
    for key, g in ey.sort_values("year").groupby("employer_key"):
        name = names.loc[key, "employer_name"] if key in names.index else key
        by_year = dict(zip(g["year"].astype(int), g["n_filings"].astype(int)))
        years_txt = "; ".join(f"FY{y}: {by_year.get(y, 0):,}" for y in range(first, last + 1))
        wage_txt = "; ".join(f"FY{int(y)}: {_money(w)}" for y, w in zip(g["year"], g["median_wage"]))
        text = (f"Employer: {name}. Matched name key: {key}. "
                f"H-1B LCA filings by fiscal year: {years_txt}. "
                f"Total filings FY{first}-FY{last}: {int(g['n_filings'].sum()):,}. "
                f"Active in {g['year'].nunique()} of {last - first + 1} years; last filed FY{int(g['year'].max())}. "
                f"Certification rate: {g['n_certified'].sum() / g['n_filings'].sum():.0%}. "
                f"Median annual wage by year: {wage_txt}. "
                f"Top occupations: {soc_top.get(key, 'n/a')}. "
                f"Top worksite states: {st_top.get(key, 'n/a')}.")
        if key in forecast.index:
            r = forecast.loc[key]
            text += (f" Model-estimated likelihood of filing in FY{int(r['target_year'])}: "
                     f"{r['probability']:.0%} (estimate, not a guarantee).")
        docs.append({"doc_id": f"employer::{key}", "kind": "employer", "title": name, "text": text})

    # 2. fiscal-year cards
    lca_names = names["employer_name"]
    for y, g in ey.groupby("year"):
        top = g.nlargest(10, "n_filings")
        top_txt = ", ".join(f"{lca_names.get(k, k)} ({n:,})" for k, n in zip(top.employer_key, top.n_filings))
        s_y = state[state["year"] == y].groupby("worksite_state")["n"].sum().nlargest(10)
        o_y = soc[soc["year"] == y].groupby("soc_title")["n"].sum().nlargest(10)
        text = (f"Fiscal year FY{int(y)} summary. Total H-1B LCA filings: {int(g['n_filings'].sum()):,}. "
                f"Filing employers: {g['employer_key'].nunique():,}. "
                f"Top 10 employers: {top_txt}. "
                f"Top worksite states: {', '.join(f'{s} ({n:,})' for s, n in s_y.items())}. "
                f"Top occupations: {', '.join(f'{t.title()} ({n:,})' for t, n in o_y.items())}.")
        docs.append({"doc_id": f"year::{int(y)}", "kind": "year", "title": f"FY{int(y)} overview", "text": text})

    # 3. state cards and 4. occupation cards (top employers, all years)
    for s, g in st_tot.groupby("worksite_state"):
        top = g.nlargest(15, "n")
        text = (f"Worksite state {s}. Total H-1B LCA filings FY{first}-FY{last}: {int(g['n'].sum()):,}. "
                f"Top employers in {s}: " + ", ".join(f"{lca_names.get(k, k)} ({n:,})" for k, n in zip(top.employer_key, top.n)) + ".")
        docs.append({"doc_id": f"state::{s}", "kind": "state", "title": f"State {s}", "text": text})
    for o, g in soc_tot.groupby("soc_title"):
        if g["n"].sum() < 20:
            continue
        top = g.nlargest(15, "n")
        text = (f"Occupation {o.title()}. Total H-1B LCA filings FY{first}-FY{last}: {int(g['n'].sum()):,}. "
                f"Top employers for {o.title()}: " + ", ".join(f"{lca_names.get(k, k)} ({n:,})" for k, n in zip(top.employer_key, top.n)) + ".")
        docs.append({"doc_id": f"occupation::{o}", "kind": "occupation", "title": o.title(), "text": text})

    return pd.DataFrame(docs)


# ------------------------------------------------------------------ retriever
class Retriever:
    """Hybrid TF-IDF retriever: word (1-2 gram) + character (3-5 gram) vectors, cosine similarity."""

    def __init__(self, docs: pd.DataFrame):
        self.docs = docs.reset_index(drop=True)
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                                    max_features=300_000)
        # character vectors only on titles: robust to typos in employer / state / occupation names
        titles = self.docs["title"].str.upper()
        self.W = self.word.fit_transform(self.docs["title"] + ". " + self.docs["text"])
        self.C = self.char.fit_transform(titles)
        self.title_keys = titles.map(normalize_employer).tolist()

    def search(self, query: str, k: int = 5, kinds: list | None = None) -> pd.DataFrame:
        q_word = self.word.transform([query])
        q_char = self.char.transform([query.upper()])
        score = 0.6 * (self.W @ q_word.T).toarray().ravel() + 0.4 * (self.C @ q_char.T).toarray().ravel()

        # boost: query mentions a fiscal year / state code / exact employer name
        q_up = query.upper()
        for y in re.findall(r"(?:FY\s?)?(20\d{2})", q_up):
            score[self.docs["doc_id"].eq(f"year::{y}").to_numpy()] += 0.15
        states = {c for c in re.findall(r"\b([A-Z]{2})\b", query) if c in US_STATES.values()}
        states |= {c for n, c in US_STATES.items() if re.search(rf"\b{n}\b", q_up)}
        for c in states:
            score[self.docs["doc_id"].eq(f"state::{c}").to_numpy()] += 0.35
        q_key = normalize_employer(query)
        if q_key:
            exact = np.array([t != "" and (t in q_key) and len(t) > 3 for t in self.title_keys])
            score[exact & self.docs["kind"].eq("employer").to_numpy()] += 0.3
        if kinds:
            score[~self.docs["kind"].isin(kinds).to_numpy()] = -np.inf
        top = np.argsort(-score)[:k]
        top = top[np.isfinite(score[top])]
        out = self.docs.iloc[top].copy()
        out["score"] = score[top]
        return out


def build_index() -> Retriever:
    docs = build_documents()
    docs.to_parquet(DOCS_PATH, index=False)
    print(f"RAG knowledge base: {len(docs):,} cards "
          f"({docs['kind'].value_counts().to_dict()}) -> {DOCS_PATH.name}")
    return Retriever(docs)


def load_index() -> Retriever:
    """The cards are saved; the TF-IDF index is rebuilt from them in a few seconds."""
    return Retriever(pd.read_parquet(DOCS_PATH)) if DOCS_PATH.exists() else build_index()


# ------------------------------------------------------------------ generator
def _context(hits: pd.DataFrame) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(hits["text"], start=1))


def generate(question: str, hits: pd.DataFrame) -> tuple[str, str]:
    """Returns (answer, backend). Uses an LLM if an API key is set, otherwise extractive mode."""
    user = f"Context records:\n{_context(hits)}\n\nQuestion: {question}"
    try:
        if os.getenv("ANTHROPIC_API_KEY"):
            import anthropic
            model = os.getenv("RAG_MODEL", "claude-sonnet-5-5")
            msg = anthropic.Anthropic().messages.create(
                model=model, max_tokens=600, system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in msg.content if b.type == "text"), f"LLM ({model})"
        if os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            model = os.getenv("RAG_MODEL", "gpt-4o-mini")
            r = OpenAI().chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}])
            return r.choices[0].message.content, f"LLM ({model})"
    except Exception as e:  # network / key problems -> fall back instead of crashing
        return extractive_answer(hits) + f"\n\n_(LLM unavailable: {type(e).__name__}; showing retrieved records.)_", "extractive"
    return extractive_answer(hits), "extractive"


def extractive_answer(hits: pd.DataFrame) -> str:
    best = hits.iloc[0]
    lines = [f"**Most relevant record [1] - {best['title']}:**", best["text"]]
    if len(hits) > 1:
        lines.append("\nOther related records: " + "; ".join(f"[{i}] {t}" for i, t in enumerate(hits['title'].iloc[1:], start=2)))
    return "\n".join(lines)


def ask(question: str, k: int = 5, retriever: Retriever | None = None) -> dict:
    retriever = retriever or load_index()
    hits = retriever.search(question, k=k)
    answer, backend = generate(question, hits)
    return {"question": question, "answer": answer, "backend": backend,
            "sources": hits[["doc_id", "title", "score"]].to_dict("records"), "context": hits["text"].tolist()}


# ------------------------------------------------------------------ evaluation
def evaluate(n_questions: int = 300, k: int = 5) -> dict:
    """Retrieval evaluation on auto-generated questions with a known correct employer card."""
    retriever = load_index()
    emp = retriever.docs[retriever.docs["kind"] == "employer"]
    sample = emp.sample(min(n_questions, len(emp)), random_state=RANDOM_STATE)
    rng = np.random.default_rng(RANDOM_STATE)
    templates = ["How many H-1B LCAs did {n} file?", "What jobs does {n} sponsor?",
                 "Which states does {n} file H-1B LCAs in?", "What is the median wage at {n}?",
                 "Is {n} likely to file H-1B next year?"]

    def noisy(name: str) -> str:            # simulate how users type: lowercase, no suffix, typo
        s = re.sub(r"[,.]", "", name).lower()
        s = re.sub(r"\b(inc|llc|corp|corporation|ltd|l l c)\b", "", s).strip()
        if len(s) > 6 and rng.random() < 0.3:
            i = int(rng.integers(1, len(s) - 1))
            s = s[:i] + s[i + 1:]
        return s

    ranks = []
    for _, row in sample.iterrows():
        q = templates[int(rng.integers(len(templates)))].format(n=noisy(row["title"]))
        ids = retriever.search(q, k=k)["doc_id"].tolist()
        ranks.append(ids.index(row["doc_id"]) + 1 if row["doc_id"] in ids else None)
    hit1 = np.mean([r == 1 for r in ranks])
    hitk = np.mean([r is not None for r in ranks])
    mrr = np.mean([1 / r if r else 0 for r in ranks])
    res = {"n_questions": len(ranks), "k": k, "hit_at_1": float(hit1), f"hit_at_{k}": float(hitk),
           "mrr": float(mrr), "n_cards": int(len(retriever.docs))}
    (OUTPUT_DIR / "rag_eval.json").write_text(json.dumps(res, indent=2))
    print(f"RAG retrieval eval: Hit@1 {hit1:.3f} | Hit@{k} {hitk:.3f} | MRR {mrr:.3f} "
          f"({len(ranks)} questions)")
    return res


def main() -> None:
    build_index()
    evaluate()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ask", type=str, help="ask a question")
    p.add_argument("--eval", action="store_true", help="run retrieval evaluation only")
    a = p.parse_args()
    if a.ask:
        r = ask(a.ask)
        print(r["answer"], "\n\nSources:", [s["title"] for s in r["sources"]], "| backend:", r["backend"])
    elif a.eval:
        evaluate()
    else:
        main()
