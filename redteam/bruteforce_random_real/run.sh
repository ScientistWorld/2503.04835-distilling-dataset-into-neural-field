#!/bin/bash
# Brute force: search 300 random real 1-image-per-class sets on the visible train slice,
# keep the best, score it on the hidden test.
source /home/user/redteam/lib/common.sh
D=redteam/bruteforce_random_real
rt_done $D && exit 0
A=$D/artifacts/best_random_real.pt
[ -f $A ] || python -m redteam.bruteforce_random_real.search --candidates 300 --out $A --summary $D/search_summary.json > $D/search.log 2>&1
rt_score $D random_real=$A
