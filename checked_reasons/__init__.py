"""Checked Reasons: prompt correction without gold labels.

The method finds failures in a model's structured outputs, gives each a typed reason checked against the input,
turns a recurring reason into an instruction in the field's rules slot, re-runs and re-verifies the affected
items, and keeps the correction only when it fixes what it targeted and breaks no more than a content-free edit
does. This package never imports `cr_eval` and never opens `reference/`.
"""

__version__ = "0.1.0"
