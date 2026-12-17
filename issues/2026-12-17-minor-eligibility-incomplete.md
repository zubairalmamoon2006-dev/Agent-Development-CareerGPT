# CS / C-MInDS minor list missed 24 of 44 companies

- **Question:** "give me the list of all the companies that put an eligibility criteria of having a CMinDS
  minor or CS Minor for non-curcuital branches during internships?"
- **What the agent answered:** 20 companies (17 from 2025-26, 3 from 2026-27). All 20 were correct.
- **What was wrong:** 24 companies were missing: Toast (2026-27) and 23 that appear only in 2024-25 or
  2023-24. It also said the companies "accepted students"; the data only says who may apply.
- **Root cause:** the tools can return every company, but the model chose narrow arguments: `year="2025-26"`
  for the blogs although no year was named, and `eligible_minor="DS"` for the portal although the question
  named both minors. The per-question note did not say which arguments to use.
- **Fix:**
  - `seasons.py` works out the minors and years from the question and gives the model the exact calls. No year
    named means every season; a named year or a single named minor is still respected.
  - The blogs list gives each role under its own year.
  - Tool output and note say "open to" / "eligible to apply", never "accepted".
- **Files:** `careergpt/seasons.py`, `careergpt/eligibility.py`, `careergpt/internships.py`,
  `careergpt/prompts.py`, `tests/test_combined_tools.py`
- **Commit:** the commit that adds this file.
- **Verification:** every internship chunk was scanned (9,459 blog, 1,298 portal) to build the list below. The
  question was asked again with the live model (`gemini-3.5-flash-lite`); see FIXES_LOG #17 for the result.

## Full list: 44 companies

\* also listed under another season.

| Season | Companies | Names |
| --- | --- | --- |
| 2026-27 | 4 | AlphaGrep Securities (CS, C-MInDS or Statistics), Ebullient Securities (C-MInDS), NK Securities (C-MInDS), Toast (CS) |
| 2025-26 | 17 | Atlassian (CS), Beltech.ai, Bloomberg, Expedia Group, Godrej Consumer Products, IBM, IDFC First Bank\*, InMobi (CS), Intivion Technologies, Layer10, Motilal Oswal, Multiplier, Netmonastery, Qrata, Qube Research\*, Samsung Research Institute Delhi ("SRI Delhi")\*, Tech Mahindra\* |
| 2024-25 | 17 | Algoquant Fintech, Antier Solutions, Cluep (C-MInDS), FanTV AI, Fractal.ai, IDFC First Bank\* (C-MInDS), Liftu.tech, Neebal Technology, Nikko (not BS Economics), Pattern Technologies, Phnyx Lab\*, Premji Invest (C-MInDS), Qube Research\* (C-MInDS), Samsara, Samsung Research Institute Delhi\*, Tech Mahindra\*, UiPath (female students only) |
| 2023-24 | 12 | ASAPP (DS), AWL Inc. (C-MInDS), CBRE, Flash.co (CS), IDFC First Bank\* (DS), KLA Tencor (minor needed only for Civil, Economics and Chemistry), Michelin India, Phnyx Lab\* (DS), Samespace, Schneider Electric (C-MInDS), Star Agriwarehousing (DS), Xalts (CS) |

Companies with no minor in brackets take either a CS or a C-MInDS / DS minor. DS minor = C-MInDS minor.
