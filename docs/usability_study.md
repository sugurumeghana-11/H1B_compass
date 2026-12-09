# H1BCompass timed user study (customer value)

**Goal:** measure how much time and how many mistakes H1BCompass saves compared with doing the same research by hand.

**Who:** 5 to 8 international students or classmates who have not used H1BCompass before.
**Time per person:** about 30 minutes.
**Design:** each person does the 3 tasks twice, once **manually** and once **with H1BCompass**. Use a different employer set for each condition so nobody remembers the answers. Alternate which condition comes first: odd-numbered participants start manual, even-numbered participants start with the tool.

## Before you start

- Pick two employer sets from the real data, A and B. Each set has one employer for Task 1, two for Task 2, and one state plus occupation for Task 3. Write the correct answers down from the processed tables first.
- In the manual condition, participants may use any public website (myvisajobs.com, h1bdata.info, the DOL files in Excel, Google), but not H1BCompass.
- Start a stopwatch when you read the task aloud and stop it when they say their final answer. Stop at 10 minutes and mark the task as not finished.

## Tasks

| Task | Question to read aloud | Correct if |
|---|---|---|
| T1 Lookup and trend | "How many H-1B LCAs did **[employer]** file in FY2024, and is its filing growing, stable or declining compared with FY2023?" | count within ±5% and trend direction right |
| T2 Comparison | "Between **[employer 1]** and **[employer 2]**, which filed more H-1B LCAs in FY2024, and which filed in more years from FY2020 to FY2024?" | both parts right |
| T3 Shortlist | "Name 3 employers that filed H-1B LCAs for **[occupation]** in **[state]** in at least 3 different years." | all 3 meet the rule |

After the tool condition, ask one question: "On a scale of 1 to 5, how much do you trust the answers, and why?" Write down what they say.

## Recording results

Fill in `docs/usability_results.csv`, with one row per person per task per condition:

```
participant,condition,task,seconds,correct,trust_1to5
P1,manual,T1,412,1,
P1,tool,T1,38,1,4
```

Then run:

```
python -m src.usability
```

This prints median time per task and condition, the speed-up, the accuracy in each condition and the average trust score, and saves them to `outputs/usability_summary.md`. Use those numbers on the value slide. Do not estimate them.

## Ethics

Use only volunteers, tell them it is a class project, and don't record names. Use P1, P2 and so on.
