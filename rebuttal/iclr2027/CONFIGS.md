# CONFIGS — paper vs code vs history, and the frozen corrected reference

Versions: **historical** = whatever produced the submitted tables (no run records, class orders or data in this checkout,
so every "recovered historical" cell is *unrecoverable*). **legacy-effective** = what `configs/fedrua_paper.yaml`
actually executes at b9f92e8. **fedrua_corrected_v1** = the new reference (`Source/configs/fedrua_corrected_v1.yaml`,
code `flcore/servers/fedrua_paper_v1.py`). It was frozen on 2026-11-07, before any scientific outcome, and has not been
tuned toward 58.38% or any submitted value. Never pool its results with legacy, v4, or E1 records.

| Item | Paper (method / App. E) | Legacy-effective (fedrua_paper.yaml @ b9f92e8) | Recovered historical | Evidence | fedrua_corrected_v1 | Comparability |
|---|---|---|---|---|---|---|
| Data allocation | IID per task; Dirichlet(α·1_K) per class | `legacy_full_raw`: every client gets all 500 train images of its classes | unrecoverable | data_utils.py `load_data` | `partitioned_normalized` + saved `train_assign.npy` (IID or Dirichlet; largest-remainder rounding; zeros allowed) | new protocol |
| Task groups / orders | 5 fixed groups, client-specific permutations ρ_k, shared clock | per-client permutation file (missing) | unrecoverable | generate_shared_class_order.py docstring | seeded groups + unique client group permutations (`make_fcl_protocol.py`, streams 0/1/2) | new protocol |
| Real-image coordinates | [0,1] → N(μ,σ) | raw [0,1], no normalization | unrecoverable | data_utils.py transform=None | normalized once by loader | changes |
| Normalization stats | μ=(0.4914,0.4822,0.4465), σ=(0.2023,0.1994,0.2010) (CIFAR-10 values) | generator NormalizeLayer CIFAR-100 stats | unrecoverable | server_ourv2.py | **CIFAR-100 stats** (0.5071,0.4867,0.4408)/(0.2675,0.2565,0.2761) for loader, generator and FGSM | paper text should change |
| Rounds per stage | 5 | 50 | unrecoverable | yaml `global_rounds` | 5 | — |
| Local optimizer | Adam 1e-3, (0.9,0.999), batch 64, no WD, no schedule | Adam lr 0.05, batch 128, ExponentialLR γ=0.99 every epoch | unrecoverable | yaml; clientbase.py | Adam 1e-3, batch 64, γ=1.0 (no schedule) | — |
| Local loss | mean real CE + λ_rep·mean replay CE, λ_rep=1 | concatenated CE | — | client_ourv2.py | `local_loss_reduction: separate`, per batch | — |
| Local AMP | not stated | autocast fp16 + GradScaler | — | client_ourv2.py | kept (fp16 autocast) | declared |
| Replay ratio | 1:1 counts | `max(10, n/(m+1))` per class when ratio unset | — | client_ourv2.py | `replay_real_synth_ratio: "1:1"` | — |
| BN buffers | uploaded with classifiers | parameters only; buffers stay client-local | — | clientbase.set_parameters | `bn_buffer_policy: fedavg_buffers` | changes eval semantics |
| Generator arch | z=100, emb 128, 4×4×512, 3 up-blocks, Tanh, no extra conv | nz=256 (hard-coded), emb dim 100, Sigmoid, extra 3×3 conv | unrecoverable | AdvancedGenerator | **kept as implemented** (Sigmoid→[0,1]→N) | paper text must change |
| Generator optimizer | Adam 2e-4, (0.5,0.999), batch 128 | same Adam; batch 64; `g_lr: 0.01` unused | — | server_ourv2.py | Adam 2e-4 (0.5,0.999), batch min(128, \|C_use\|), one sample per label | — |
| Generator budget | "100 epochs" (undefined) | g_steps 2000 | unrecoverable | yaml | `g_steps` set from the measured profile (see PLAN.md) | **newly specified, not recovered** |
| Generator loss | λ_cls=1 CE, λ_kd=1 KL(p_k‖p_θ), λ_stat=0.1 | multi_signal weights, kd_weight 0.5 with T=2, bn 1.0 channel-normalized, routed subsets ≥16 | — | server_ourv2.py 1113–1297 | as paper; KL not detached on the teacher side; L_stat = mean_k d_k(full batch), raw layer sum | — |
| Grad clip | not stated | 10.0 | — | yaml | 10.0 | declared |
| Teacher vocabulary | all labels | masked to observed classes | — | `_mask_unobserved_teacher_logits` | all labels | — |
| Multi-expert weight | exp(−β·JS), β=1 | `multi_signal` (entropy·BN·trust) | — | scorer.py | as paper | — |
| Singleton weight | e^{−β₁H}e^{−β₂d_k(X_y)}s_k, β₁=1, β₂=0.01 | entropy_bn_trust β_e 0.1, β_bn 1e-6, per-sample BN | — | yaml | as paper | — |
| Update deviation | s_k=exp(−α[Δ−τ·med]_+), α=1, τ=1.5, Δ vs pre-update reference | max(0.25, 1−div/median) vs post-aggregation model | — | `_set_client_trust` | as paper, computed at upload | — |
| Classifier replay | SGD 1e-3, momentum 0.9, batch 128, 50 epochs, 200/usable class | Adam, 1 pass, batch 128, CE(logits/2) weighted; **stale optimizer** | — | AUDIT #1, #11 | as paper; fixed synthetic set; class-structured batches 8 classes × 16; fresh SGD per boundary | — |
| Server-replay BN mode | not stated | train mode (running stats updated by synthetic data) | — | — | **BN layers in eval mode** during server replay and FGSM | newly specified |
| Adversarial term | λ_adv=0.5, FGSM 8/255 in pixel space | λ_adv 1.0, ε 0.03 normalized | — | attacks.py | as paper (`pixel_fgsm`) | — |
| Gate | 1{mean_{k∈K_y} d_k(X_y) ≤ τ}, τ = 75th pct of first clean batch | per-sample selected-teacher distance < batch median | — | density_gate | as paper; τ via `np.percentile` (linear) over the 8 sub-batches of batch 0 | — |
| Expert bank | latest snapshots, no expiry | current_only | — | cache.py | current_only (= latest under full participation) | — |
| Generator broadcast | versioned | legacy_every_round | — | yaml | boundary_versioned | — |
| Eval checkpoint | unclear | post_consolidation (yaml) / pre (code default) | unrecoverable | server_ourv2.py | post_consolidation | — |
| Seeds | "five runs" | seed 0 | unrecoverable | E1 manifests | seeds 0–4; seed s selects protocol s and torch/numpy seeds | new seed protocol |

## Per-table configuration map
| Table / claim | Config that produced it | Status |
|---|---|---|
| Table 1 (CIFAR-10/100, ImageNet main) | unknown | **unrecoverable** from this checkout |
| Table 2 (Dirichlet α=0.5) | unknown | unrecoverable |
| Table 3 (ablations) | unknown; E1 matrix is a later reduced-budget pilot | unrecoverable |
| New rebuttal tables | `fedrua_corrected_v1` + `configs/iclr2027_*.yaml` matrices | see RESULTS.md |
