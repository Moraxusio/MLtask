#!/usr/bin/env bash
# Always isolate generated files from the reference results.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
root=$PWD
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
py="$(realpath -s "${PY:-.venv/bin/python}")"
mode=${1:-junyi}
case "$mode" in
    junyi) sets=(junyi);;
    full) sets=(mooc junyi ednet);;
    *) echo 'Usage: bash run.sh [junyi|full]' >&2; exit 2;;
esac
mkdir -p runs
dest="$(mktemp -d "$root/runs/train.XXXXXXXX")"
echo "Experiment directory: $dest"
a=agent_paper/code
mkdir -p "$dest"/{private/agent,data,results,sources,agent_paper/tables}
cp -R scripts agent_paper "$dest/"
cp agent_paper/source/data.sha256 "$dest/sources/checksums.sha256"
cp verify.py "$dest/"
cd "$dest"
for f in data/junyi.zip data/mooc.zip private/agent/ednet.zip; do
    if [[ -f "$root/$f" ]]; then ln -s "$root/$f" "$f"; fi
done
export DEVICE="${DEVICE:-$("$py" -c 'import torch; print("cuda:0" if torch.cuda.is_available() else "cpu")')}"
if [[ "$mode" == full ]]; then
    bash scripts/download.sh
    if [[ ! -e private/agent/ednet.zip ]]; then
        curl -fsSL --retry 2 https://huggingface.co/datasets/Lucy9999/EdNet-KT1/resolve/main/EdNet-KT1.zip -o private/agent/ednet.zip
    fi
    sha256sum -c sources/checksums.sha256
    "$py" scripts/contacts.py mooc
else
    bash scripts/download.sh junyi
fi
"$py" scripts/contacts.py junyi
for ds in "${sets[@]}"; do
    for cohort in "$ds" "${ds}2"; do
        "$py" "$a/prepare.py" "$cohort"
        "$py" "$a/memory.py" "$cohort"
        seeds=(1729)
        if [[ "$ds" == "$cohort" ]]; then seeds+=(2027 4099); fi
        for seed in "${seeds[@]}"; do
            (cd private/agent && "$py" "$dest/scripts/sequence.py" --device "$DEVICE" "${cohort}_align:$seed")
            for script in rank evaluate audit; do
                "$py" "$a/$script.py" "$cohort:$seed"
            done
        done
    done
done
"$py" "$a/probe.py" "${sets[@]}"
OMP_NUM_THREADS=1 "$py" "$a/benchmark.py" "${sets[@]}"
"$py" "$a/check_data.py" "${sets[@]}" "${sets[@]/%/2}"
"$py" "$a/collect.py" "${sets[@]}"
"$py" "$a/extension.py" "${sets[@]}"
"$py" verify.py agent_paper/tables
echo "New tables: $dest/agent_paper/tables"
