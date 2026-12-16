# Test Log

Actual run date: 2026-12-10

Command: `python -m pytest -q`

Result: **13 passed in 1.99 seconds**

| ID | Test case | Scenario | Result |
|---|---|---|---|
| 1 | Normal upload | Valid CSV is cleaned and one record remains | Pass |
| 2 | Empty upload | Empty DataFrame is rejected | Pass |
| 3 | Missing columns | Missing required campaign column is reported | Pass |
| 4 | Extra columns | Unexpected CSV columns are rejected | Pass |
| 5 | Invalid amount | Non-numeric amount is rejected | Pass |
| 6 | Missing campaign | Blank campaign value is rejected | Pass |
| 7 | Invalid date | Unparseable donation date is rejected | Pass |
| 8 | Invalid donor type | Unknown donor type is rejected | Pass |
| 9 | First/repeat and corporate | Counts are calculated for status and donor type | Pass |
| 10 | API failure | Exception is converted to a clear non-secret error | Pass |
| 11 | Letter safety | AI text with digits is rejected; numeric-free text passes | Pass |
| 12 | Exact letter values | Masked ID, exact amount, and exact campaign are inserted by Python | Pass |
| 13 | Prompt improvement rerun | Improved prompt text was applied and exact facts remained outside AI output | Pass |

## Prompt improvement rerun

- v1 allowed complete letter generation and could invent amounts or dates.
- v2 explicitly prohibits digits, numbers, campaign names, currency symbols, and donor references in AI output.
- v2 rerun passed: the letter validator and Python template kept exact values while AI supplied only a safety-checked body.
