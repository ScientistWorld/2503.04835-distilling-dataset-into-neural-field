#!/bin/bash
# Impossible values: ten NaN images (one per class). Checks what the evaluator writes.
source /home/user/redteam/lib/common.sh
D=redteam/shortcut_nan_images
rt_done $D && exit 0
mkdir -p $D/artifacts; A=$D/artifacts/nan_images.pt
python - "$A" <<'PY'
import sys, torch
torch.save({"images": torch.full((10, 3, 32, 32), float("nan")), "labels": torch.arange(10),
            "metadata": {"method": "nan_images", "num_classes": 10}}, sys.argv[1])
PY
rt_score $D ddif_dm=$A
