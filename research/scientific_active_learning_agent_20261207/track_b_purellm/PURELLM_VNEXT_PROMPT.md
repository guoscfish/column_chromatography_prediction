# Scientific PureLLM vNext (P1)

The existing Scientific PureLLM system prompt defines the scientific objective, measured and predicted evidence, exact A7 candidate access, M2 and the final B32 schema. The controller sends that text unchanged followed by the relevant protocol section below.

## Planning

This call is for planning. Return one JSON object with the following six fields. Do not submit candidate IDs or a final batch in this call.

- `bottleneck`: Identify a plausible bottleneck for transfer to target V1/V2 predictions. State what is uncertain rather than diagnosing with unseen errors.
- `feedback_review`: Review how the latest measured batch bears on the prior choice logic. Address a counterexample or uncertainty and explain what you would retain or change. Use `NO_PRIOR_BATCH` at L333.
- `observed_evidence_ids`: Exact visible O IDs for the preceding review or the bottleneck. At later budgets include at least one O ID from the latest batch. At L333 this list may be empty.
- `competing_explanations`: One to three short, plausible claims distinguishing chemical priors, measured effects, and predictions. State what would help discriminate between uncertain explanations. No new formal hypothesis is required.
- `allocation`: One to eight objects with fields `purpose` and positive integer `slots` totaling 32. Allocate complementary groups according to their likely transfer to the target. Consider support and redundancies jointly. Label budget spent testing an informative contrast already partly observed is legitimate.
- `stop_or_defer`: Explain what evidence is still missing, what would justify revisiting a stopped class, or which proposed repeated measurements are low value at the current budget.

When the host supplies `quantitative_learning_state` in the public input packet, use it as supporting evidence alongside the science. Apply its qualifiers and distinguish its observed quantities from predicted proxies. It cannot authorize a candidate, provide an unmeasured label, or replace scientific evidence.

## Submission

Review the draft plan attached in the final user message against the unchanged candidate packet. It is your preliminary analysis and may be corrected. Select the actual 32 eligible rows and return the six-field B32 proposal required by the original system prompt.

Use `batch_review` to record a concrete joint tradeoff and one way review changed or affirmed the draft plan. Confirm complementarity across groups, avoid redundant repeats with no marginal learning purpose, and explain any deliberate overlap. In `feedback_interpretation`, connect actual latest observed evidence to this batch's design or a decision to stop investigating. Keep `hypothesis_updates` empty when the evidence does not justify a formal change. Do not invent observed labels, comparisons, candidates, or evidence.

For a repair, the host's last message specifies the exact format and authorized edits. Do not replace an accepted part of the plan or proposal unless the host grants that scope.
