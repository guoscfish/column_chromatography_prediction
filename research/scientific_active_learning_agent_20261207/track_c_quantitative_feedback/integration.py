"""Build H1 and H2's shared state from the canonical scientific packet."""

import numpy as np

from research.llm_numerical_overnight_20261205 import task_d

from .state import ENDPOINTS, build_learning_state


def build_for_stage(state, fit, stage):
    context = stage.context
    l = list(context.observed.values())
    u = list(context.candidates.values())
    aliases = {context.all_row_ids[alias]: alias for alias in context.observed}
    by_round = [[] for _ in range(context.round)]
    checkpoints = [None] * context.round
    for canonical in state.context.ids(state.labeled):
        facts = context.facts.get(canonical)
        if facts is None:
            continue
        alias = aliases[canonical]
        card = context.observed[alias]
        number = facts["acquisition_round"]
        checkpoint = facts["acquisition_checkpoint_sha256"]
        if checkpoints[number] not in (None, checkpoint):
            raise ValueError("observation round binds multiple pre-query checkpoints")
        checkpoints[number] = checkpoint
        by_round[number].append({"id": alias,
                                 **{f"true_{end}_ml": card[f"{end}_ml"] for end in ENDPOINTS},
                                 **{f"pred_{end}_ml": card[f"premeasurement_prediction_{end}_ml"]
                                    for end in ENDPOINTS}})
    if any(len(rows) != 32 for rows in by_round):
        raise ValueError("the authorized prequential history must contain exactly one B32 per completed round")
    history = [{"round": number, "checkpoint_sha256": checkpoints[number], "records": rows}
               for number, rows in enumerate(by_round)]
    model = task_d.load_model(state.checkpoint(), fit["fit"]["checkpoint_state_hash"])
    predicted = task_d.cuda.predict(model, state.context, state.labeled)
    if predicted.shape != (len(l), 6) or not np.isfinite(predicted).all():
        raise RuntimeError("current predictions do not bind the authorized L")
    current = {aliases[key]: {"V1": float(row[1]), "V2": float(row[4])}
               for key, row in zip(state.context.ids(state.labeled), predicted, strict=True)}
    # The complete original candidate population is a fixed label-free reference.
    # Its membership survives transitions from current U to acquired L.
    target = [{"id": context.all_row_ids[row["id"]], "smiles": row["smiles"],
               "conditions": row["conditions"], "descriptors": row.get("descriptors", {})}
              for row in [*u, *(row for row in l if "acquisition_round" in row)]]
    latent = task_d.phase_integrity.checked_array(state.directory, fit, "latent").astype(np.float64)
    if latent.shape != (len(l) + len(u), 128) or not np.isfinite(latent).all():
        raise RuntimeError("latent geometry does not bind ordered L/U")
    labeled, pool = latent[:len(l)], latent[len(l):]
    distance_squared = (np.square(pool).sum(axis=1)[:, None] + np.square(labeled).sum(axis=1)[None, :]
                        - 2 * pool @ labeled.T)
    nearest = dict(zip(state.context.ids(state.pool), np.sqrt(np.maximum(distance_squared.min(axis=1), 0)), strict=True))
    for card in l:
        if "acquisition_round" in card:
            nearest[context.all_row_ids[card["id"]]] = 0
    status = {"current_u_gradient_ivr": {"checkpoint": context.checkpoint, "status": "diagnostic_only"},
              "training_aware": {"checkpoint": context.checkpoint, "status": "held"},
              "response_contrast": {"checkpoint": context.checkpoint, "status": "held"}}
    report = build_learning_state(u, l, history, state.context.preprocessing["target_scales"],
                                  checkpoint=context.checkpoint, current_predictions=current,
                                  target_rows=target, qualified_scores=status,
                                  geometry={"nearest_observed_distance": {key: round(float(value), 9)
                                                                         for key, value in nearest.items()}})
    return report
