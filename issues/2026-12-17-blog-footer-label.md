# "Sources used" left out the blogs

- **Question:** the CS / C-MInDS minor question in
  [2026-12-17-minor-eligibility-incomplete.md](2026-12-17-minor-eligibility-incomplete.md).
- **What the agent showed:** 17 companies from the 2025-26 blogs, but "Sources used: Internship portal" only.
- **What was wrong:** the blogs were used and cited, and should have been listed.
- **Root cause:** the prompt tells the model to write readable names ("Past placement blogs 2025-26"),
  but the code looked for the raw label `placement_blog_2025-26`. The same mismatch made the fact check
  report cited companies as having no source, which forced an unneeded rewrite of the answer.
- **Fix:** `source_cited()` accepts "placement blog(s)" followed by one or more years, "2025-26 placement
  blogs", and the blogs named with no year. A different year does not count. The footer and the fact check
  both use it.
- **Files:** `careergpt/middleware.py`, `tests/test_combined_tools.py`
- **Commit:** the commit that adds this file.
- **Verification:** new offline test; in the live run the footer sources were the internship portal and all
  three blog years. The frontend already shows the raw blog label as "Blogs", so it did not change.
