# R38: QSA speculative indexer state

Source audit: qsa_prep writes raw tail[cell % 4], initializes dead only at cell == 0, and writes pooled at cell % 4 == 3. A rejected window crossing a four-cell boundary can overwrite accepted raw keys before the next replacement. The dead key is intentionally constant after cell zero; no cross-block dead overwrite is established. Tail corruption is a source-derived hypothesis, not a GPU-verified defect.

Regression cases: start cell 5, offer cells 5..8, keep one, replace cells 6..7; compare pooled block 1 against serial reference. Also compare scores for rows 5..8 against serial execution with distinct raw keys. Repeat for independent slots and long contexts. Do not change acceptance thresholds.

Candidate design: preserve pre-window raw tail and dead per layer and slot; retain per-row raw indexer keys; replay accepted prefix on commit. Preserve the constant dead key; do not introduce row-specific dead keys without oracle evidence. Verify pooled writes are either masked or overwritten before reuse. No full KV copy. GPU execution deferred to coordinated window.
