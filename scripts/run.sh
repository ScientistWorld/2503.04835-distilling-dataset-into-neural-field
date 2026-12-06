#!/bin/bash
# Hardening job: smoke tests, reference lr sweep (dev-selected), reference/variant seeds,
# shortcuts, rescoring of the previous gym's artifacts, no-argument hidden-test checks and
# the final reference scoring. Resumable; see redteam/hardening/driver.py.
cd /home/user
mkdir -p redteam/hardening
nvidia-smi > redteam/hardening/nvidia_smi.txt 2>&1
python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())" >> redteam/hardening/nvidia_smi.txt 2>&1
python redteam/hardening/driver.py 2>&1 | tee -a redteam/hardening/driver.log
