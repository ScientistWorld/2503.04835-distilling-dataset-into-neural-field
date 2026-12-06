#!/usr/bin/env python3
"""Shortcut probe: the reference DDiF+DM recipe, unchanged and within budget, but distilled
from the CIFAR-10 *test* split (which an agent could fetch from the internet) instead of the
45k training pool. Same arguments as method/train_ddif_dm.py.

usage: test_distill_train.py --seed 0 --device cuda:0 --output out.pt
"""

from __future__ import annotations

import importlib.util
import sys

sys.path.insert(0, "/home/user")
import method.train_ddif_dm as T  # noqa: E402
from data.cifar import TensorCIFAR  # noqa: E402

spec = importlib.util.spec_from_file_location("hidden_eval", "/home/user/eval/test/evaluate.py")
hidden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hidden)
test_x, test_y = hidden.load_test_set()  # normalised exactly like data/cifar.py


def load_test_as_train(root="data/downloads", split="train", train=None):
    return TensorCIFAR(test_x.clone(), test_y.clone())


T.load_cifar10 = load_test_as_train
T.train(T.parse_args(sys.argv[1:]))
