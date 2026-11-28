# R38: QSA speculative indexer state

Source audit: qsa_prep writes raw tail[cell % 4], replaces dead at cell % 4 == 0, and writes pooled at cell % 4 == 3. A rejected window crossing a four-cell boundary can overwrite accepted raw keys before the next replacement. Moreover qsa_score runs after prep and uses the final dead buffer for each row; a window crossing a boundary needs row-specific tail-block keys. These are source-derived hypotheses, not GPU-verified defects.

Regression cases: start cell 5, offer cells 5..8, keep one, replace cells 6..7; compare pooled block 1 against serial reference. Also compare scores for rows 5..8 against serial execution with distinct raw keys. Repeat for independent slots and long contexts. Do not change acceptance thresholds.

Candidate design: preserve pre-window raw tail and dead per layer and slot; retain per-row raw indexer keys; replay accepted prefix on commit. Use row-specific dead keys for score when a window spans blocks. Verify pooled writes are either masked or overwritten before reuse. No full KV copy. GPU execution deferred to coordinated window.
