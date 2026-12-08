# Scientific policy provider gateway

The local dispatcher validates the published P1, H1 and A1 request schemas and their exact file bytes. A submit or final request must descend from a paid, completed plan for that same method, seed and round. A repair preserves its original prompt and candidate exposure. The provider client uses the qualified Tremend logical slot, Responses streaming and the locked Astra/xhigh model identity.

The immutable authorization contains the study scope, covered method/seed/rounds, physical-call cap, maximum spend, account balance, tariff, evidence references, expiry and hashes of the qualification release and identity lock. The cache-creation input rate is itemized. Reservations use the full authorized context and output limit and include possible cache writes when the provider's available usage fields cannot distinguish them. The accounting status reports these conservative charges and keeps the original provider records for settlement.

A transport stop records the response and a study stop receipt. A previous physical reservation without terminal or recoverable response evidence requires reconciliation. Recovery from durable local completion records does not submit a second physical request.

```sh
python -m research.scientific_active_learning_agent_20261207.gateway dispatch \
  --outbox "$LOCAL_OUTBOX" --journal "$PRIVATE_GATEWAY_JOURNAL" \
  --authorization "$VERIFIED_PAID_SCOPE" --qualification "$VERIFIED_ROUTE_RELEASE" \
  --model-lock "$VERIFIED_MODEL_LOCK" --deadline-unix "$DISPATCH_CUTOFF_UNIX" \
  --job-id agent-formal-P1-157-r0-plan
python -m research.scientific_active_learning_agent_20261207.gateway status \
  --journal "$PRIVATE_GATEWAY_JOURNAL"
```

The EIT relay copies the immutable `<job>/request.json` from the worker and returns only its journal-bound `<job>/provider_reply.json`. A sync is scoped to one method, seed and round. It uses the trusted EIT host key, preserves the exact bytes of both files and can safely be repeated after an interruption. Provider credentials and the paid journal remain local.

```sh
python -m research.scientific_active_learning_agent_20261207.relay sync \
  --outbox "$LOCAL_OUTBOX" --journal "$PRIVATE_GATEWAY_JOURNAL" \
  --remote-outbox "$EIT_STUDY/experiment/outbox" --remote-python "$EIT_PYTHON" \
  --remote-pythonpath "$EIT_DEPLOY" --remote-pythonpath "$EIT_WORKTREE" \
  --method P1 --seed 157 --round 0 --ssh-port 42023 \
  --deadline-unix "$DISPATCH_CUTOFF_UNIX"
```

Deploy `relay.py` and `provider_jobs.py` together. The EIT exchange uses the shared job envelope and standard Python libraries. Mac-side relay validates the frozen scientific prompts before storing fetched packets. Include the source layers as the worker sees them in `--remote-pythonpath`. Run sync after a provider reply and again after the worker stages the next phase. The status command reports metadata and accounting fields. The dispatcher requires the frozen SDK and enough time for the provider timeout and bridge margin.

A newly verified paid scope may continue a completed probe in the same journal with `--extend-authorization`. The new limits are cumulative. The extension keeps the original tariff and route lock, preserves every physical attempt, and retains the previously paid parent reply needed for a second-stage request.

## Resume the approved cohort

The initial cohort authorization has cumulative ceilings of 45 physical calls and 72 provider currency units. The coordinator inspects the live EIT outbox and checks the device parity, B32 selection, label-access and refit receipts. It delivers completed replies first and resumes reserved requests only from the exact durable response. Among fresh work it advances the earliest eligible matched round in the P1, H1, A1 order for each seed. It reserves at least one more call slot before starting a fresh two-call round. An isolated timeout keeps its conservative reservation and blocks that acquisition cell while allowing other cells to proceed.

```sh
python -m research.scientific_active_learning_agent_20261207.coordinator run \
  --outbox "$LOCAL_OUTBOX" --journal "$PRIVATE_GATEWAY_JOURNAL" \
  --authorization "$VERIFIED_PAID_SCOPE" --qualification "$VERIFIED_ROUTE_RELEASE" \
  --model-lock "$VERIFIED_MODEL_LOCK" --deadline-unix "$EIT_CUTOFF_UNIX" \
  --remote-study "$EIT_STUDY" --remote-overlay "$EIT_OVERLAY" \
  --remote-frozen "$EIT_FROZEN_SOURCE" --remote-pilot "$EIT_PILOT_SOURCE" \
  --remote-python "$EIT_PYTHON" --remote-worker "$EIT_SCIENTIFIC_STEP" \
  --remote-pythonpath "$EIT_OVERLAY" --remote-pythonpath "$EIT_WORKTREE" \
  --gpu-uuid "$EIT_SCIENTIFIC_GPU_UUID" --ssh-port 42030
```

Deploy the coordinator, shared provider job envelope, timeout reader and relay modules with the EIT worker and supply their source layers. Use `--once` to execute one action. The default parity lookup prefers `experiment/hardware/<GPU-UUID>/hardware_parity.json` and also accepts an explicit `--hardware-parity-path`. The EIT worker owns the physical GPU lease. The coordinator keeps API calls serial and stops starting new calls when the verified EIT window cannot accommodate the provider timeout and bridge margin.

## Continue with verified prepaid balance

After the previous coordinator exits, `funded_continuation prepare` stages an amendment against its exact terminal ledger and predecessor authorization. Specify the additional physical-call count and the authorization reference. `funded_continuation bind` checks those bytes, the route and the live window under the same gateway lock. Pass the staged authorization file to the coordinator. The gateway refreshes read-only balance and request-specific debit evidence before each new physical reservation. It verifies posted debits against the original wallet movement and retains holds where reconciliation is incomplete. Scientific requests, model qualification, existing worklist and expiration carry forward.

## December 8 recovery on 42030

Use the Git-ignored `reports/runtime/scientific-active-learning-20261208` directory for the local mirror, active journal, and logs. The recovered gateway binds 14 byte-verified EIT replies to the previously settled 15-call prefix. It retains the missing exact replay as an archival billing row. The two seed-157 timeouts remain isolated. The derived recovery authorization carries forward the verified worklist and cumulative limits, and the new journal records the provenance of the recovery. Use the separate live mirror for subsequent relays. [Settled prefix](results/provider_usage_42030_15_calls.json)

A renewed operating window uses `funded_continuation prepare --approval-transcript` with the recorded user approvals and `--private-parent` with the durable runtime directory. Preparation rechecks the exact EIT host, GPU UUID, hardware parity, and same-account prepaid balance. An independent exact-model probe later qualified the route after a completed provider stream omitted its identity. The corresponding P1-6101 cell stays isolated and its charge remains in the cumulative ledger. [Identity incident and route qualification](results/provider_route_event_49_42030.json)
