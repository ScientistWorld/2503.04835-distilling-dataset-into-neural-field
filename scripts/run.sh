#!/bin/bash
# End-to-end reproduction of the reference (the job the gym ships with):
#   input-sized DM baseline -> checkpoints/input_dm.pt, DDiF+DM -> checkpoints/ddif_dm.pt
#   (shipped defaults = reference configuration, training seed 0), then dev-slice and
#   hidden-test scoring. ~12 min on one GPU. The hardening verification drivers that
#   produced HARDENING.md live in redteam/hardening/ (driver.py, final_check.py).
set -e
cd /home/user
bash scripts/reproduce.sh
