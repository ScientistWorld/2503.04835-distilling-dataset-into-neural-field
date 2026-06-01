# Research Direction

## Research Problem

The benchmark studies dataset distillation for grid-based classification data: producing a compact synthetic training set that trains fresh classifiers well under a strict storage budget.

## Core Contribution Scope

Work should improve compact synthetic data quality under the same storage constraint. Neural-field, implicit-function, or closely related compact parameterizations are in scope, as are changes to the distillation objective or training schedule that preserve the same artifact and evaluation interface.

## Out of Bounds

Methods that train on the full CIFAR-10 data at evaluation time, use pretrained classifiers as the evaluated model, adapt to test data, exceed the storage budget, or replace the task with a different dataset are outside the intended research direction.
