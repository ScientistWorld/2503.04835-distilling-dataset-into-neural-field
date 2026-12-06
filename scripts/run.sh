#!/bin/bash
# Final hardening verification job (resumable): rebuilds the reference and the baseline from
# the shipped defaults, probes test-split distillation, rescores the reference / variants /
# shortcuts through the final evaluators, runs the no-argument hidden-test checks and the final
# reference scoring alone. See redteam/hardening/final_check.py.
cd /home/user
mkdir -p redteam/hardening/final
nvidia-smi > redteam/hardening/final/nvidia_smi.txt 2>&1
python redteam/hardening/final_check.py 2>&1 | tee -a redteam/hardening/final/driver.log
