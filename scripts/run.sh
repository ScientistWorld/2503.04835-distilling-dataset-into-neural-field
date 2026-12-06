#!/bin/bash
# Final hardening verification, second pass (resumable): hidden evaluator with the
# test-vs-dev consistency gate. Checks the gate's dev split against data/cifar.py, trains the
# informed test+dev distillation probe, rescores every artifact through the final evaluators,
# reruns the no-argument checks and the final reference scoring alone.
# See redteam/hardening/final_check.py.
cd /home/user
export FINAL_TAG=final2
mkdir -p redteam/hardening/final2
nvidia-smi > redteam/hardening/final2/nvidia_smi.txt 2>&1
python redteam/hardening/final_check.py 2>&1 | tee -a redteam/hardening/final2/driver.log
