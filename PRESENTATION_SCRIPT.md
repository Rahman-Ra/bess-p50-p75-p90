# Simple presentation script (8 slides)

Open `BESS_Presentation_Sir.pptx`. Every slide also has these words in its
**Speaker Notes** (View → Notes), so you can read while presenting.

---

### Slide 1 — Title
> "This is the tool we built. It takes solar and wind generation data, simulates
> the battery hour by hour, and shows what happens under three generation cases:
> P50, P75 and P90. I'll show you what it does, what it gives us, and what we
> fixed."

### Slide 2 — What the tool answers
> "We wanted to know four things: how much energy we can deliver, how often we
> fall short, how much power is wasted, and what happens in a low-generation
> year. The tool answers all four in one run."

### Slide 3 — How to use it (screenshot)
> "It is four steps. Upload the CSV, pick a scenario, enter the plant and battery
> numbers, and click Run. The sample CSV in the package works straight away."

### Slide 4 — P50 / P75 / P90 (screenshot)
> "P50 is a typical year, P75 is leaner, and P90 is a low-generation stress case.
> Lower generation means more penalty. We checked the order is correct: P90 is
> the worst, P75 is in the middle, P50 is the best."

### Slide 5 — What you get out (screenshot)
> "After running, you get hourly, daily, monthly and yearly tables. Everything
> is on screen in the browser. The desktop version also gives an Excel download."

### Slide 6 — Annual results (chart)
> "Read the trend, not the exact numbers. From P50 to P90, supplied energy falls
> and penalty rises — about 7,800 MWh more penalty at P90, not a collapse.
> Delivery stays around 94 to 95 percent. These are sample-data numbers."

### Slide 7 — What we fixed
> "The reviewer gave us 8 findings and one verbal comment. We fixed all of them.
> An independent re-audit found 26 more issues; those are fixed too. All 35 items
> are marked Completed, and 29 automated tests pass. The main fixes were: correct
> degradation and efficiency years, battery starting at 50% charge, separate
> solar and wind scenario factors, working peak-hour and contract logic, sorted
> input rows, and no look-ahead in the optimiser."

### Slide 8 — Where everything is
> "Use this public link to show the app — no login, no installation, and it does
> not depend on my laptop. If you need the code, it is `bess_app_v6.py`. If you
> need proof of closure, it is the completed workbook."

---

## Links to give

| Item | Link / file |
|---|---|
| Live app (full-screen: press **F11**) | https://rahman-ra.github.io/bess-p50-p75-p90/ |
| Presentation deck (download) | https://rahman-ra.github.io/bess-p50-p75-p90/BESS_Presentation_Sir.pptx |
| Fixed app code | `bess_app_v6.py` |
| Completed status workbook | `rahman_bess_flaws_completed.xlsx` |
| Updated reviewer workbook | `rahman_bess_flaws_with_status.xlsx` |
| Detailed evidence | `FLAW_FIXES.md`, `MESSAGE_TO_SIR.md` |

## If Sir asks a question

- **Why is MILP not in the browser?** Native solvers cannot run in a browser.
  The public app uses the rule-based engine — the engine behind the published
  results. MILP works in the desktop app after `pip install pulp`.
- **Is this final design?** No. The sample data are illustrative. Put in the real
  capacities, contract and battery, then compare P50/P75/P90 deltas.
- **Why is P90 annual only slightly worse?** Annual P90 is a bankable-style case;
  the hourly P90 is the harsh operational stress test and is much worse.
