"""Production layer around the frozen IPO first-day return model.

Modules: config (settings and paths), schema (input contract), domain
(out-of-domain checks), ledger (hash-chained logs), registry (model
registry and status workflow), predict (pricing-call scoring and pricing
curve), monitor (outcomes, drift, triggers, holdout replay) and report
(model card and validation report). Command line: `python -m src.production`.
"""
