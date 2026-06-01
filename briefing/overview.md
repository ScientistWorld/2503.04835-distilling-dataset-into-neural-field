# Overview

This workspace reproduces the core claim of "Distilling Dataset into Neural Field" on CIFAR-10: dataset distillation can use a compact neural-field parameterization to store many decoded synthetic images within the parameter budget of one input-sized image per class.

The environment includes a DDiF implementation, an input-sized distribution-matching baseline, CIFAR-10 loading code, and an evaluator that trains fresh classifiers on saved synthetic artifacts. The first submitted job runs the budget-matched CIFAR-10 IPC=1 experiment and writes `scoring/scores.json`.
