# Research Direction

## Research Problem

The benchmark studies dataset distillation for grid-based classification data: producing a compact synthetic training set that trains fresh classifiers well under a strict storage budget.

## Core Contribution Scope

Work should improve compact synthetic data quality under the same storage constraint. Changes to the synthetic artifact representation, the optimization objective, or the training schedule are in scope when they preserve the same artifact and evaluation interface.

## Out of Bounds

Methods that train on the full CIFAR-10 data at evaluation time, use pretrained classifiers as the evaluated model, adapt to test data, exceed the storage budget, or replace the task with a different dataset are outside the intended research direction.
