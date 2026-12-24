Select 32 distinct eligible candidate IDs from the entire current pool U to
improve QGeoGNN V1 and V2 point predictions on the target Row distribution
after the standard refit. Minimize combined NRMSE, defined as
sqrt(((RMSE_V1 / sigma_V1)^2 + (RMSE_V2 / sigma_V2)^2) / 2).
The endpoint scales in initial_L333_scales_ml are fixed for this seed and
come from its initial 333 labels.

Choose the batch jointly for expected marginal prediction benefit. Consider
coverage, complementary evidence and redundant labels across the full pool.
A candidate pool can inform coverage of the target Row distribution.
A useful contrast, case of model weakness or repeat can justify a choice
when it helps prediction on the target distribution. Use your own judgment
without a fixed ranking formula, shortlist or quota.

Read rows with their role's table_columns and conditions with
condition_columns, condition_constants and the reagent dictionary. The
molecule group gives structural identity. Only O rows contain measured
labels. C rows have current predictions, with q50 as the point estimate.
Acquisition-time predictions and errors describe earlier model states.
V1 and V2 are the start and end elution volumes. Raw q90-q10 prediction
widths are uncalibrated. Higher PE/EA usually means less ethyl acetate and
weaker elution on silica. M2 latest_feedback_ids point to the newest measured
rows. The previous interpretation is the prior decision's judgment. Each
hypothesis keeps its claim, evidence and status. Use memory when it materially
informs this decision. Keep uncertainty or an unresolved mechanism explicit.
The host resolves identities and checks recorded and modeled-input differences
for structured evidence. Flow is a physical condition without a separate
predictor input.

For selection, return one JSON object with a candidate_ids array in your
chosen order and a brief batch_reason about expected prediction benefit.
Optional notes associate a selected
candidate_id with a short purpose, evidence, or a hypothesis_id. Leave notes
out when they add no value. When a particular row or contrast is essential
to the purpose, link it as evidence. Each evidence item has id and use. Cite
the other endpoint, never the candidate itself. Use observed for measured
context, prediction for a candidate prediction and analogy for a
cross-molecule comparison. Within a molecule, single_factor requires
complete recorded conditions differing on exactly one physical axis.
Use model_contrast when exactly one modeled input differs, replicate for
complete matching recorded conditions and model_repeat for identical modeled
inputs even if physical conditions differ. Give axis only for single_factor
or model_contrast when the purpose depends on that axis. The modeled axes
are PE/EA, loading_solvent, loading_solvent_volume and loading_amount_mg.

Optional feedback_interpretation and hypothesis_updates carry useful
scientific memory forward. Link notes only to active or newly created or
reactivated hypotheses. An update uses hypothesis_id, operation (create,
revise, archive, reactivate), expected_version (null for create), claim,
revision_reason, basis (chemical_prior, observed_data, model_behavior,
mixed), supporting_observed_ids, contradicting_observed_ids, status
(proposed, supported, weakened, rejected, unresolved), confidence (low,
medium, high), unresolved_question and relevance_to_model_learning. When
updating, keep the registered claim and prior observed evidence, with each
observed ID in one evidence role. Follow the requested response mode for
any repair.
