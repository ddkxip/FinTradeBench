# Historical Benchmark Construction

These scripts implement stages of the original FinTradeBench
benchmark construction and development-time evaluation pipeline.

They are preserved to document the generation and scaling of
the extended 1,400-question research collection.

## Components

- generate_question_variants.py:
  Company and temporal question scaling.

- generate_benchmark_responses.py:
  Development-stage reference-answer generation.

- prepare_human_annotation_task.py:
  Preparation of development human-review materials.

- calculate_human_alignment.py:
  Development-time human and automated evaluator alignment.

- extract_golden_responses.py:
  Reference-answer selection.

## Relationship to Core400

These scripts represent the historical construction pipeline,
rather than the final Core400 experimental evaluation pipeline.

Subsequent benchmark filtering, human quality control,
finalization, and evaluation utilities are provided separately
in the parent src directory.

Exact regeneration may depend on historical model versions,
external APIs, original financial evidence, and human decisions.
The released benchmark should be treated as the frozen
research artifact.
