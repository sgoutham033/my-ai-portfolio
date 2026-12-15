# Test Log

Run command: `python -m unittest discover -s tests -v`  
Runner: Python `unittest`; no Streamlit server or live Groq request was started.

| # | Test input / check | Result |
|---:|---|---|
| 1 | Load the 23-row bundled synthetic CSV | PASS |
| 2 | Empty CSV bytes | PASS — clear empty-file validation error |
| 3 | CSV missing required `pickup_zone` | PASS — missing column reported |
| 4 | Completed trip plus cancelled trip with a fare | PASS — cancellation counted; cancelled fare excluded from fare/km |
| 5 | Trip starting at 23:55 and ending next day at 00:15 | PASS — assigned to pickup hour 23 |
| 6 | Four fare/km ratios including a 1,000 fare/km outlier | PASS — outlier excluded from fare/km; all four trips remain in demand |
| 7 | Two low, one high completed rating, plus a cancelled low rating | PASS — low-rating share is 2/3 |
| 8 | Invalid cancellation value `maybe` | PASS — clear validation error |
| 9 | Invalid start timestamp | PASS — warning shown; row omitted from hourly grouping |
| 10 | Rating outside 1–5 | PASS — excluded from rating denominator with warning |
| 11 | Valid and malformed/incomplete AI JSON | PASS — valid answer accepted; invalid responses rejected |
| 12 | Follow-up payload with an input trip identifier | PASS — identifier is absent; payload contains aggregates only |
| 13 | Follow-up prompt contract | PASS — source-of-truth, denominator, missing-data, and no-profiling rules present |
| 14 | Sample brief figures | PASS — trip count, peak hour, and cancellation percentage match hand checks |
| 15 | Sample zone/hour allocation heuristic | PASS — suggestion rows include source and destination zones |
| 16 | Groq response with no choices | PASS — clear empty-response error |

## Prompt change and re-test

One change was made to the follow-up prompt: it was strengthened to explicitly prohibit recalculating/inventing figures, require an unavailable-data response when a table cannot answer a question, define the cancellation and low-rating denominators, and clarify that demand includes cancelled attempts while fare/km excludes cancelled trips and flagged outliers.

Re-test: the offline prompt-contract test and the full 16-test suite pass. **Whether this improves actual model answers is inconclusive**: no live Groq request was made, so this checks the prompt's written constraints and app behavior, not model response quality.
