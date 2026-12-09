#!/usr/bin/env bash
set -euo pipefail

# This workstation relay uses existing SSH identities and only mirrors sealed reports.
key=${1:?local EIT SSH key path}
idt_run=${2:?IDT experiment root}
eias_metrics=${3:?EIAS final metrics root}
local_state=${4:?local relay state directory}
mode=${5:-wait}
[[ "$mode" == wait || "$mode" == once ]]
mkdir -p "$local_state"
options=(-i "$key" -o 'HostKeyAlias=[eias-member.eitech.edu.cn]:42003' -o IdentitiesOnly=yes
    -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=8)

quote() {
    local value=$1
    printf "'"
    while [[ "$value" == *"'"* ]]; do
        printf '%s%s' "${value%%"'"*}" "'\\''"
        value=${value#*"'"}
    done
    printf "%s'" "$value"
}

receive=$(cat <<'RECEIVE'
set -euo pipefail
out=$1
phase=$2
mkdir -p "$out"
incoming=$(mktemp -d "$out/.idt-$phase.XXXXXX")
tar -xf - -C "$incoming"
test -s "$incoming/manifest.sha256"
test -s "$incoming/idt_complete.json"
(cd "$incoming"; sha256sum -c manifest.sha256 >/dev/null)

destination="$out/$phase"
if [[ -e "$destination" ]]; then
    cmp "$incoming/manifest.sha256" "$destination/manifest.sha256"
    rm -r -- "$incoming"
else
    mv -T "$incoming" "$destination"
fi
printf 'Verified IDT export %s\n' "$(date -Is)" > "$out/$phase.finished"
RECEIVE
)

mirror() {
    local phase=$1 src idt_port eias_port
    if [[ -s "$local_state/$phase.done" ]]; then return; fi
    src="$idt_run/publish/$phase"
    for idt_port in 42002 42038; do
        if ssh "${options[@]}" -p "$idt_port" root@idt-member.eitech.edu.cn \
            "test -s $(quote "$src/manifest.sha256")"; then
            for eias_port in 42058 42111; do
                if ssh "${options[@]}" -p "$idt_port" root@idt-member.eitech.edu.cn \
                    "tar -C $(quote "$src") -cf - ." |
                    ssh "${options[@]}" -p "$eias_port" root@eias-member.eitech.edu.cn \
                        "bash -c $(quote "$receive") _ $(quote "$eias_metrics") $(quote "$phase")"; then
                    date '+%Y-%m-%dT%H:%M:%S%z' > "$local_state/$phase.done"
                    printf '%s %s mirrored from IDT %s to EIAS %s\n' \
                        "$(cat "$local_state/$phase.done")" "$phase" "$idt_port" "$eias_port"
                    return
                fi
            done
        fi
    done
    return 0
}

while :; do
    for phase in fixed_reference_full fusion_core fusion_fl; do mirror "$phase"; done
    if [[ "$mode" == once || ( -s "$local_state/fixed_reference_full.done" && -s "$local_state/fusion_core.done" &&
          -s "$local_state/fusion_fl.done" ) ]]; then break; fi
    sleep 60
done
