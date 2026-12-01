# Project scope and development record

## Find My Dog

The first prototype ranks dog candidates from an attributed image gallery. A pretrained visual encoder creates a vector for each photo, and cosine similarity ranks candidate identities. Identical query pixels are excluded from the gallery results. The interface supports side-by-side comparison and a local shortlist.

This is a candidate-retrieval prototype. It does not establish ownership, contact shelters, recognize humans, or present similarity as a calibrated identity probability.

## Room Planner

The second prototype runs the original CubiCasa5K pretrained floor-plan model. Predicted semantic regions become room, wall, and opening geometry. A user supplies one measured length to set the physical scale, then places furniture with editable dimensions.

Furniture overlap checks are deterministic geometry operations on the displayed prediction. They are not learned furnishing recommendations. Detection errors and scale errors can affect overlap warnings.

## Reproducibility and verification

- Preserve upstream source licenses and checkpoint provenance.
- Record actual dataset selections and exclude evaluation ground truth from inference inputs.
- Run a CPU pilot on public samples and report the measured sample size and metrics.
- Provide cached inference results for static demos and local inference for new uploads.
- Use real development commits. Team-member identities and human contributions must be filled in truthfully by the team.

## Course deliverables

The repository supplies source, model-download instructions, pinned dependencies, and usage documentation. All source comments and interface text are in English. The team is responsible for its presentation under the course's no-LLM-generated-slides requirement.
