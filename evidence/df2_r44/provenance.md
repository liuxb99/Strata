# R44 provenance (2026-11-29 ~06:50 CST)

Narration-vs-disk audit at round start: the R44 fused-verifier narration from the
pre-compaction context did NOT correspond to on-disk state.
Evidence: git log HEAD=8c9ed13; git objects 7e50a1b / 64a61b5 do not exist
(git cat-file); reflog shows no R44 commits; origin/feature branch tip = 8c9ed13;
no df2_fused_prefix / raggify-knob strings anywhere in ~/AI checkouts; no
evidence/df2_r44 dir; df2_dual_fused_test.cpp absent.

Ground truth on HEAD (8c9ed13): R43 commit 3bb5544 ALREADY shipped the ragged
grouped GDN prefix kernels (gdn.metal: commit 0x300 verify / 0x400 commit,
per-group rinfo table word0=set word1=row0 word2=(keep<<8)|parity word3=ntok,
grid.y=groups) with GPU parity in engine/metal/tests/gdn_parity.cpp, and
window.cpp carries raggify_ group plumbing + rows_/rinfo_ per-row tables.
R44 is therefore rebuilt ON TOP of these primitives, not re-invented.

GPU lease: df2-r44 (gpu_token.sh, granted 95 min at round start).
