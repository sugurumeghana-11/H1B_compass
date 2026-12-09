# Final video: live demo script (about 4 minutes)

Run on the **real** data after `colab_run.py` finishes. Start the app with `streamlit run app/app.py`. In Colab you can expose it with a tunnel, or run it locally from the downloaded `outputs/` and `data/processed/` folders. Before recording, pick real employers that have plenty of filings and check that each question below gives a clean answer.

| # | Tab | What to do | What to say |
|---|---|---|---|
| 1 | 🔎 Employer search | Type part of a big employer's name and select it | "Five years of filings, wages, top jobs and states in one place. Evidence strength is Strong, and the model estimate shows how often scores like this were right on the held-out year." |
| 2 | ⚖️ Compare employers | Pick 2 or 3 employers in the same field | "Historical trend comparison: who files every year, who is growing, and who stopped. Each employer gets its own caveats." |
| 3 | 🧭 Research assistant | Ask: "Compare **[A]** vs **[B]**" | "Every number has a citation. Open the Evidence panel to see the table each fact came from." |
| 4 | 🧭 Research assistant | Ask: "Top employers for **[occupation]** in **[state]**" | "This is what a student actually needs: a shortlist for their field and location." |
| 5 | 🧭 Research assistant | Ask: "Will **[A]** sponsor me for H-1B?" | "Guardrail: it won't predict visa outcomes. It shows the evidence and sends the student to their DSO or an attorney." |
| 6 | 🧭 Research assistant (optional, needs an API key) | Ask any question with `ANTHROPIC_API_KEY` set | "The AI only rewrites our verified draft. If it adds any number that isn't in the evidence, the grounding check rejects it." |
| 7 | 🤖 Model results & trust | Scroll to Calibration and Assistant evaluation | "Validated results: test-year metrics against the baseline, a calibration chart, and assistant accuracy, guardrail and grounding scores." |

Tips:
- Record the screen at 1080p, zoom the browser to 125% and close other tabs.
- If something fails while recording, re-record that part rather than explaining it away.
