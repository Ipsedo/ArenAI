# Push of one training update on the gun elevation command — run 580, save_5 / save_7 / save_8

| field | value |
|---|---|
| date | 2026-12-18 |
| question | does a real training update itself push the armed canon_y μ positive (gun down) at the onset of the elevation bias? |
| instrument | `arenai_agent_sigma_gradients --kl_breakdown` (build of 2026-12-18 01:36, HEAD `a4a15eba`, same model code as `66e9a1a0`), GPU alone (training 580 stopped) |
| protocol | 30 episodes per save and side (1000, 550); each 300-step rollout × 32 tanks replayed through a full actor update (4 epochs, no KL stop, `actor_optim.pt` loaded), parameters restored after; shift = mean over all rows (armed and dry) of $(\mu_{new}-\mu_{old})/\sigma$ at the last record of the update |
| prediction | true ⟹ shift_canon_y > 0 from save_7, ≈ 0 at save_5 |
| exports | `outputs/train_580_ppo_liquid/probes/kl/save_{5,7,8}_side{1000,550}_kl.csv` |

| save, side | updates | shift_canon_y (σ) | se |
|---|---|---|---|
| s5, 1000 | 7 | −0.0073 | 0.0218 |
| s5, 550 | 13 | +0.0158 | 0.0162 |
| s7, 1000 | 8 | −0.0192 | 0.0230 |
| s7, 550 | 17 | +0.0024 | 0.0200 |
| s8, 1000 | 8 | −0.0067 | 0.0266 |
| s8, 550 | 17 | −0.0161 | 0.0382 |

## Reading

- Nothing found: every shift is within 1 se of 0. Not a refutation: the test is underpowered.
- Push needed to explain the drift: armed μ canon_y 0.006 → 0.116 from s7 to s11 (`save_7_save_11.md`),
  about 4 × 90 = 360 updates, σ ≈ 0.25 ⟹ ≈ 0.0012 σ per update (less once diluted by dry rows).
  The per-update sd is 0.06–0.08 σ: detecting it at 2 se would take ≈ 10⁴ updates per save.
- Lead (not measured): a per-update sd of ≈ 0.07 σ with no restoring force gives a random-walk range
  of $\sqrt{360}\times0.07\approx1.3\,\sigma\approx0.33$ in μ over s7 → s11, wider than the observed 0.11. A drift
  without a systematic push is enough, if consecutive updates are not anti-correlated. Consistent
  with the onset co-moving with the canon α reaching its floor (`elevation_bias_timeline.md`).
- Next measurement of the problem: the restoring force, i.e. whether consecutive save-to-save μ
  moves of canon_y are mean-reverting before the α floor and not after (per-update μ trajectory
  from the training itself, or the existing saves s0–s11 read for armed μ canon_y).
