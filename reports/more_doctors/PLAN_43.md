# Approach 43 plan: channel dropout for every strong model

**Preregistered 2026-12-25 11:30 CET.** Seen before writing: all Approach 41 scores, and training-log AP for part of Approach 42, where `fuse4_tcn_aug` beat `fuse4_tcn` in 31 of 42 paired fits (mean +0.009). No held-out F1 of an Approach 42 model had been computed.

**Question.** Does hiding whole channels during training (probability per channel and window) help the other strong models, and is more of it better?

| Name | Change from its parent |
|---|---|
| `tcn_o15_aug` | `tcn_o15` + channel dropout 0.15 |
| `sub4_tcn_aug` | `sub4_tcn` + channel dropout 0.15 |
| `fuse4_tcn_aug30` | `fuse4_tcn` + channel dropout 0.30 |
| `fuse4_gru_aug` | `fuse4_gru` + channel dropout 0.15 |

5 seeds, same recipe and protocols. **Primary `A43_aug`:** equal average of `tcn_o15_aug`, `sub4_tcn_aug`, `fuse4_tcn_aug`, `fuse4_tcn_aug30` and `fuse4_gru_aug`, temperature per model, plug-in threshold, Wake mask; same gate against the same control. Secondary: 0.5/0.5 with `A41_all`, the plateau99 and Platt rules, and each model against its parent.

**Addendum, 2026-12-25 12:20 CET, before any Approach 43 held-out score.** Approach 42 showed that channel dropout makes models over-predict, which temperature scaling cannot fix. The primary is unchanged. The secondary of main interest is now `A43_aug` and `A43_plus` (0.5 `A42_all` + 0.5 `A43_aug`) with `prior+temp` calibration.
