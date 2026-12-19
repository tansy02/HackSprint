# Three-minute demo

## Ten minutes before

1. `python preflight.py` must end with "All required checks passed".
2. `streamlit run app.py`, preset **Live: agents + Daytona**. The sidebar shows ✅ next to each provider you will mention.
3. Do one full live run. It warms everything up and saves the report that a replay would use.
4. `python preflight.py --leaks-only` must show zero sandboxes.
5. Reload the page, close the sidebar (`«`), and zoom so that all four cards fit.

If Nosana is down, use the preset **Canned patches + Daytona** and say that the patches are prepared.
Qwen Cloud is not in use at the moment (the account is not activated), so do not say that it wrote any of the patches.

## Script

| Time | Say | Do |
|---|---|---|
| 0:00–0:30 **Problem** | A single AI debugging agent often ships a plausible but brittle fix. Our bug: a flash sale with 10 units in stock sells 50. One test fails, and several different patches look right. | Show the page. |
| 0:30–1:05 **Different agents** | Four agents get the same failure, each with its own category of root cause: boundary, race condition, type/null, algorithm logic. All four run on an open-weight Qwen coder model hosted on Nosana GPUs. | Click **Fan out** as you start. Point at the model name and inference time on each card. |
| 1:05–1:50 **Daytona** | The bug is first reproduced in a sandbox. Then every patch gets its own Daytona sandbox, all at once. Model-written code never runs on this laptop. With our snapshot, the sandboxes have no network access. | Point at the sandbox ids and "Network blocked: yes". |
| 1:50–2:25 **Verification** | Passing the tests is not enough. Some patches fail the original tests. A global lock can pass all six and still deadlock on an unknown product: our deterministic regression check catches that. LLM-written edge cases only influence the ranking, because generated tests can be wrong. | Point at "Original tests" and "Regression checks" on the cards, then at the winner. |
| 2:25–3:00 **Close** | Wall-clock time against the sum of all agents, and every sandbox deleted. The output is the best-ranked verified candidate with its evidence, as a report you can paste into a pull request. It passed all mandatory checks; that is evidence, not proof. | Point at the top banner, scroll to the result, click **Download fix report**. |

Real models answer differently each time. Describe what the cards show, not what you expected. If no patch passes
everything, the page says "No fully verified candidate" and shows the best partial one: that is the product being honest.
With the canned patches the outcome is always the same: agents 1 and 3 fail the tests, agent 4 passes the tests but fails
the regression check, agent 2 wins.

## If something breaks

| What you see | What to do |
|---|---|
| One card says **PROVIDER FAILED** | Keep going: the others are unaffected. Say which provider failed. No fallback provider is set at the moment. |
| **Replay of run … at …** | The live run failed and the last good one is shown. Say that it is a recording. |
| The LLM providers are down | Preset **Canned patches + Daytona**: real sandboxes, prepared patches, labelled on every card. |
| No network at all | Preset **Offline fallback**. Say that it is local, not isolated, and that the sandbox timing is simulated. |
| The app itself is stuck | `python orchestrator.py --local --canned` in a terminal: the same pipeline without the browser. |

## Afterwards

`python preflight.py --leaks-only`. If it lists anything: `python preflight.py --delete-leaks`.
