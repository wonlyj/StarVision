# Round 2 execution agent

1. Verify `SHA256SUMS` before any work and stop if a controlled file differs.
2. Treat `DATA_ROOT`, `RSCC_JSONL`, `BASE_MODEL`, and `LICENSE_APPROVAL_FILE` as read-only.
3. Run one `run_round2.sh` stage at a time; do not bypass failed R0, CUDA/BF16, license, parameter-budget, identity, resource, H1/H2/H3, or evaluation gates.
4. Run every immutable capacity and learning-rate candidate. Stop for human H1 after capacity, H2 after learning-rate, run both three-seed head and aligned safe-target LoRA final stages, then stop for H3. Never create or edit approval JSON; filesystem read-only status is not a platform gate.
5. Preserve event-disjoint splits. Select checkpoints only on the development split; official test is inaccessible until H3 and never contributes to model selection.
6. Never enable, fabricate, export, or evaluate broad affected-area evidence. Building-damage footprint is not an affected area.
7. Never install packages, use network access, edit repository files, commit, or push from the training host.
8. Let `official-test` derive the reference bundle from frozen `test.jsonl`, run the H3-selected head/LoRA pair, and measure its own resource report. Never hand-create, substitute, or edit reference/prediction/resource JSON; save all generated artifacts beneath `RUN_OUTPUT_DIR` only.
