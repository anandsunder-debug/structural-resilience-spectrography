# Integration contract

Every dataset must declare:
- graph/operator family and directionality;
- source system and provenance (repository, version/commit, extraction time);
- node/edge identity and topology evidence type;
- timestamp format, sampling interval, timezone, and alignment method;
- workload/capacity assumptions and units;
- missingness, interpolation, filtering, and normalization policies;
- feature definitions, orientation, and valid ranges;
- train/test split identifier and random seed.

Reject silent mixing of directed load-aware SRI with symmetric Laplacian-derived features. Preserve raw inputs and transformation manifests. Derived features must be traceable to source records.
