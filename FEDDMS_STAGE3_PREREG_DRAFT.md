# Stage 3 pre-registration: DRAFT (not final, not yet binding)

Written 2026-12-12, before any Stage 3 analysis code exists and before any snapshot of the selected recovery configuration exists. It becomes binding when the UNRESOLVED items in `docs/FedDMS_design_reconstructed.md` are settled and this file is renamed `FEDDMS_STAGE3_PREREG.md` and committed. It must be committed **before** the selected configuration's snapshots are loaded.

## Fixed now (from the master prompt)
- **Data:**
  - snapshots of the configuration selected in `FEDDMS_CHECKPOINT2_RECOVERY.md` (seed 0, `cifar100_T5_K20_shared_dir0.5_n450_seed0`), dumped on the Stage 2 schedule;
  - not the R0 A01 snapshots, which were already opened for the recovery diagnosis.
- **Boundaries:** b = 1 and b = 3.
- **Variants:** T0, T-probe, T-A1, T-A1K, T-A2u, T-A2r, T-reference. **Arms:** fixed backbone, full model.
- **Common student protocol:**
  - the same generator G and the same example set X = P ∪ S′ with |X| = S;
  - the same batch order and 10 epochs;
  - SGD 1e-3, momentum 0.9; BN eval; T = 1; λ_KD = 1; the same fallback.
- **Probes:** 10 per class, frozen, from the saved generator version with fixed seeds.
  - Validity: strictly correct with a − b ≥ 1e-6 after the fp32 cast.
  - Targets are stored fp32 and computed fp64.
- **Projection constants:** ρ = 0.5; γ = clip(ρ·log(a/b), 0.01, 5); R = 10·‖W_g‖_F; τ = 1e-6; constraint generation adds the top m = 5.
- **Solver gate:** an UNKNOWN label rate above 1% fails that variant. Every solve is checked by the fp64 verifier.
- **Linear probe:** fit on calibration rows 450–499, scored on test rows 500–599 (implementation: `flcore/common/diagnostics.linear_probe`, ridge 1e-2, fp64).
- **Multiplicity:** Holm correction if more than one variant goes to confirmation.

## UNRESOLVED (blocks finalisation)
These are copied from the reconstruction:
- the definitions and thresholds of abandonment criteria 1–7;
- the T-A variant definitions (Round 3 §3);
- the endpoints;
- κ_i and the barycenter;
- the H definition;
- the A2-C degree constraints and budgets;
- the seed list.

Also open: whether the criteria should be amended in light of the Checkpoint 2 finding that teachers lose old classes on real data while still classifying synthetic samples correctly.
