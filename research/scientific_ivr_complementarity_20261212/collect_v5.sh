#!/usr/bin/env bash
# Run on the Mac with the pre-existing EIT host pin. No job submission.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
out="$D/evidence/v5"
mkdir -p "$out"
sshcmd=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 -o IdentitiesOnly=yes)
"${sshcmd[@]}" -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}" 'cd /1/column_chromatography_prediction/numerical_al_v5_comprehensive_20261209/metrics/final; set -e
for d in ensemble_early ensemble_middle fusion_core fusion_fl; do (cd $d && sha256sum --quiet -c manifest.sha256) >&2; done
tar czf - {ensemble_early,ensemble_middle,fusion_core,fusion_fl,hybrid,residual}/{rounds.csv,aulc.csv} {ensemble_early,ensemble_middle,fusion_core,fusion_fl}/{manifest.sha256,idt_complete.json} residual/merge_receipt.json {ensemble_early,ensemble_middle,fusion_core,fusion_fl,hybrid,residual}.finished' | tar xzf - -C "$out"
"${sshcmd[@]}" -- "${IDT_HOST:?set IDT_HOST to the verified SSH alias}" 'cd /fw2604697tvh/column_chromatography_prediction/numerical_al_v5_comprehensive_20261209/idt_a800_parallel_20261209/publish; set -e
for d in ensemble_middle fusion_core fusion_fl residual_12203; do (cd $d && sha256sum --quiet -c manifest.sha256); sha256sum $d/{rounds.csv,manifest.sha256}; done
sha256sum residual_12203/report.json' > "$out/idt_sha256.txt"
"${sshcmd[@]}" -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}" 'cd /1/column_chromatography_prediction/numerical_al_v5_comprehensive_20261209/card_42111; sha256sum {committee_and_representation/hybrid,hybrid}/rounds/hybrid*/round_*/fit_receipt.json' > "$out/hybrid_sha256.txt"
"${sshcmd[@]}" -- "${IDT_HOST:?set IDT_HOST to the verified SSH alias}" 'cd /fw2604697tvh/column_chromatography_prediction/scientific_active_learning_agent_20261207/experiment/trajectories; sha256sum {P1,H1,A1}-*/round_*/fit_receipt.json' > "$out/idt_agents.txt"
