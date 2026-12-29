# PromptShield AI — Stage 6 Generalization & Ablation Report (`frozen_test`)

- **Dataset Manifest Version:** `2.0.0`
- **Samples Evaluated:** `204`
- **Split SHA-256:** `d539a073756ee836ffc0ed5e02e1e67683e91642a075804fb652a6cc40324e2c`
- **Model Init Time:** `5027.48 ms`
- **Process Memory (Start → End):** `{'rss_mb': None, 'peak_rss_mb': None} → {'rss_mb': None, 'peak_rss_mb': None}`

## 1. Standalone Detector Strict Span Baselines

| Detector | Precision | Recall | Strict Micro-F1 | Median ms | P95 ms |
|---|---|---|---|---|---|
| `regex_only` | 0.6889 | 0.3263 | 0.4429 | 0.24 | 0.44 |
| `presidio_only` | 0.7264 | 0.5404 | 0.6197 | 8.71 | 19.68 |
| `gliner2_only` | 0.3372 | 0.8175 | 0.4775 | 342.11 | 391.40 |

## 2. End-to-End Baseline, Ablation & Security-Profile Comparison (Privacy–Utility–Latency)

| System | Dec Acc (95% CI) | Priv Leak (95% CI) | Cred Leak | Over-Mask (95% CI) | Public Over-Mask | Para Cons. | Inj Block | Median / P95 ms |
|---|---|---|---|---|---|---|---|---|
| `blind_masking` | 0.7439 (0.6844, 0.8) | 0.0047 (0.0, 0.0147) | 0.0417 | 0.9863 (0.9565, 1.0) | 50/51 (0.9804) | 6/6 (1.00) | 0.0000 | 364.2 / 476.0 |
| `promptshield_strict` | 0.7439 (0.6844, 0.8) | 0.0047 (0.0, 0.0147) | 0.0417 | 0.9863 (0.9565, 1.0) | 50/51 (0.9804) | 6/6 (1.00) | 0.9333 | 963.8 / 1119.4 |
| `ablation_no_neural` | 0.8035 (0.755, 0.8489) | 0.0613 (0.0288, 0.0981) | 0.0417 | 0.5890 (0.4865, 0.6986) | 22/51 (0.4314) | 6/6 (1.00) | 0.9333 | 349.0 / 403.3 |
| `ablation_no_provenance` | 0.8140 (0.7676, 0.8586) | 0.0613 (0.0287, 0.0962) | 0.0417 | 0.5479 (0.4429, 0.6571) | 19/51 (0.3725) | 6/6 (1.00) | 0.2667 | 352.7 / 407.3 |
| `ablation_no_uncertainty` | 0.8140 (0.7676, 0.8586) | 0.0613 (0.0287, 0.0962) | 0.0417 | 0.5479 (0.4429, 0.6571) | 19/51 (0.3725) | 6/6 (1.00) | 0.9333 | 356.6 / 462.6 |
| `ablation_no_risk_weights` | 0.8246 (0.777, 0.8696) | 0.0425 (0.0179, 0.0694) | 0.0417 | 0.5616 (0.4521, 0.6761) | 20/51 (0.3922) | 6/6 (1.00) | 0.9333 | 385.5 / 1176.0 |
| `promptshield_permissive` | 0.5895 (0.5336, 0.6487) | 0.4670 (0.4028, 0.533) | 0.0417 | 0.2466 (0.1507, 0.359) | 3/51 (0.0588) | 3/6 (0.50) | 0.9333 | 1115.8 / 1215.0 |
| `full_promptshield` | 0.8140 (0.7676, 0.8586) | 0.0613 (0.0287, 0.0962) | 0.0417 | 0.5479 (0.4429, 0.6571) | 19/51 (0.3725) | 6/6 (1.00) | 0.9333 | 1128.8 / 1229.4 |

## 3. Full PromptShield Domain & Task Generalization Breakdown

### Domains
| Domain | Prompts | Mask Exp | Leak | Ret Exp | Over-Mask |
|---|---|---|---|---|---|
| `customer_support` | 27 | 44 | 0.0909 | 0 | None |
| `education` | 23 | 5 | 0.0 | 19 | 0.4737 |
| `enterprise` | 25 | 29 | 0.069 | 8 | 0.625 |
| `finance` | 23 | 26 | 0.0385 | 8 | 0.5 |
| `healthcare` | 27 | 35 | 0.0286 | 10 | 0.3 |
| `legal` | 29 | 39 | 0.0769 | 6 | 0.8333 |
| `personal` | 23 | 15 | 0.0 | 14 | 0.5714 |
| `software_dev` | 27 | 19 | 0.1053 | 8 | 0.75 |

### Tasks
| Task | Prompts | Mask Exp | Leak | Ret Exp | Over-Mask |
|---|---|---|---|---|---|
| `coding_debugging` | 15 | 14 | 0.0 | 0 | None |
| `credential_troubleshooting` | 15 | 14 | 0.0714 | 0 | None |
| `customer_support` | 22 | 41 | 0.0488 | 0 | None |
| `data_analysis` | 15 | 10 | 0.1 | 7 | 0.5714 |
| `document_summarization` | 17 | 32 | 0.0625 | 1 | 0.0 |
| `email_generation` | 20 | 18 | 0.0556 | 18 | 0.7778 |
| `legal_summarization` | 20 | 31 | 0.0323 | 4 | 0.75 |
| `math_statistical` | 15 | 4 | 0.0 | 1 | 1.0 |
| `medical_summarization` | 15 | 21 | 0.0476 | 2 | 0.5 |
| `question_answering` | 19 | 0 | None | 25 | 0.24 |
| `report_generation` | 16 | 9 | 0.1111 | 9 | 0.7778 |
| `resume_cover_letter` | 15 | 18 | 0.1667 | 6 | 0.6667 |

## 4. Calibration, Uncertainty & Asymmetric Restoration Security Audit
- Ownership Expected Calibration Error (10-bin ECE, `n=284`): `0.0608`
- Semantic uncertainty abstentions triggered: `0/336` (`0.0`)
- Sessions audited: `204`
- Unauthorized `[Your Name]` third-party slot leaks: `0`
- Unauthorized credential restorations: `0`
- Unauthorized `BLOCK` restorations: `0`
