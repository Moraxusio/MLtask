#!/usr/bin/env bash
set -eu
mkdir -p data logs private results
chmod 700 data private
get_archive() {
    if [ ! -f "data/$1.zip" ]; then
        curl -fLS --retry 3 --connect-timeout 30 "$2" -o "data/$1.partial"
        unzip -Z1 "data/$1.partial" | grep -F "$3" >/dev/null
        mv "data/$1.partial" "data/$1.zip"
    fi
    grep " data/$1.zip$" sources/checksums.sha256 | sha256sum -c -
}
if [[ "${1:-full}" != junyi ]]; then get_archive mooc https://lfs.aminer.cn/misc/moocdata/data/MOOCCube.zip user_video_act.json; fi
get_archive junyi https://www.kaggle.com/api/v1/datasets/download/junyiacademy/learning-activity-public-dataset-by-junyi-academy Log_Problem.csv
