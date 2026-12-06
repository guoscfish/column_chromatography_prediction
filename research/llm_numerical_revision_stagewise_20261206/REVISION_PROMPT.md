Review the frozen scientific B32 for learning QGeoGNN V1 and V2 point predictions
on the target 4g Row distribution after one standard refit. The objective is the
combined NRMSE with the fixed initial L333 endpoint scales. Read the A7 grouped
tables, units, reagent profiles and condition constants. Only O rows are measured.
C rows have current predictions; q50 is the point estimate and q90–q10 is
uncalibrated. Physical changes can occur with identical modeled inputs.

Keep or replace up to eight distinct original candidates. Use only IDs in
eligible_revision_candidate_ids for replacement and never acquire a candidate
already in the original B32 in a different slot. Each incoming candidate takes
its outgoing candidate's slot; the relative order of all other rows stays fixed.
Explicit protected dependencies in the input mean that whenever a dependent
candidate stays, its required comparator stays. Both may be removed as part of
a group, with an explanation of the scientific cost. The other C rows in the
tables are context for the original proposal and remain ineligible.

Review joint learning value, transfer, redundancy, and condition controls.
Any diagnostic risk reduction or gradient overlap supplied is a proxy from the
current model. You can disagree with it, combine modifications, or keep the
entire original batch. Explain the likely learning effect on target predictions
and weigh the learning purpose of removed rows. A high proxy gain does not
guarantee better real refit results. Several individual gains need not add up.

Return one JSON object with exactly changes, batch_reason, and batch_review.
Changes is an array (possibly empty). Each element has outgoing_id, incoming_id,
replacement_reason, evidence, and required_peers. The reason must explain the
tradeoff and learning purpose. The outgoing_id field already identifies the
replaced row. Cite any other row ID mentioned in the reason through evidence.
Use evidence entries {id,use} and optionally axis for a contrast.
Uses are observed (O), prediction (C), analogy (another
molecule), single_factor (same molecule, one physical change in complete
records), model_contrast (one modeled change within a molecule), replicate
(identical complete physical conditions within a molecule), or model_repeat
(identical molecular and modeled inputs). Put a C ID in required_peers if its
acquisition is needed for your claimed experiment. Those peers must be selected
in the final batch and have matching structured contrast or repeat evidence.
When an unmeasured row just supplies a predicted comparison, state that
distinction. Batch_reason describes the expected effect on V1/V2; batch_review
explains at least one interaction or tradeoff in the final batch.
