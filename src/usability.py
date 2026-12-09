"""
Summarise the timed user study (docs/usability_study.md).

Input : docs/usability_results.csv  (participant, condition [manual|tool], task, seconds, correct, trust_1to5)
Output: outputs/usability_summary.md
Run   : python -m src.usability
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from config import OUTPUT_DIR  # noqa: E402

CSV = ROOT / "docs" / "usability_results.csv"


def main() -> None:
    if not CSV.exists():
        raise SystemExit(f"Fill in {CSV} first (see docs/usability_study.md).")
    d = pd.read_csv(CSV)
    d = d[d["participant"].astype(str).str.strip() != ""]
    if d.empty:
        raise SystemExit("No results recorded yet.")
    n_people = d["participant"].nunique()
    t = d.pivot_table(index="task", columns="condition", values="seconds", aggfunc="median")
    acc = d.pivot_table(index="task", columns="condition", values="correct", aggfunc="mean")
    lines = ["# H1BCompass user study results", "", f"Participants: {n_people}", "",
             "| Task | Manual median (min) | Tool median (min) | Speed-up | Manual correct | Tool correct |",
             "|---|---|---|---|---|---|"]
    for task in t.index:
        man, tool = t.loc[task].get("manual"), t.loc[task].get("tool")
        lines.append(f"| {task} | {man / 60:.1f} | {tool / 60:.1f} | {man / tool:.1f}x | "
                     f"{acc.loc[task].get('manual', float('nan')):.0%} | {acc.loc[task].get('tool', float('nan')):.0%} |")
    per = d.pivot_table(index="participant", columns="condition", values="seconds", aggfunc="sum").dropna()
    lines += ["", f"Median total time for all 3 tasks: manual {per['manual'].median() / 60:.1f} min, "
                  f"tool {per['tool'].median() / 60:.1f} min "
                  f"(saves {(per['manual'] - per['tool']).median() / 60:.1f} min per person)."]
    if len(per) >= 5:
        p = wilcoxon(per["manual"], per["tool"]).pvalue
        lines.append(f"Wilcoxon signed-rank test, manual vs tool total time: p = {p:.3g} (n = {len(per)}).")
    trust = d.loc[d["condition"] == "tool", "trust_1to5"].dropna()
    if len(trust):
        lines.append(f"Average trust in the tool's answers: {trust.astype(float).mean():.1f} / 5.")
    (OUTPUT_DIR / "usability_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
