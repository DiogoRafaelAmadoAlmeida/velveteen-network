# Contributing

Contributions should preserve the from-scratch foundation-model requirement, local-first operation, transparent provenance, and accurate reporting.

## Development setup

Create an isolated Python environment and install the project with its development extra. Run the tests and format/lint checks used by the current project configuration before submitting changes. Do not add a hosted model dependency or import pretrained weights.

## Data and artifacts

Every added training source must include an explicit license and provenance record. Do not commit large datasets, user conversations, model weights, secrets, or local runtime databases. Checkpoint artifacts should be independently reproducible and accompanied by metadata.

## Protocol changes

For a protocol change, document the trust assumptions, validation rules, failure modes, and compatibility/version behavior. Avoid assuming global consensus or one canonical model. Explain whether a change affects deterministic aggregation, rollback, privacy, or branch compatibility.

## Research claims

Separate established techniques from hypotheses. Include baselines and resource accounting. Do not claim safety from signatures or complete unlearning from rollback.
