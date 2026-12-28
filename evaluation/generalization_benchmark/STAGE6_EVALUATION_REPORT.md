# PromptShield AI — Stage 6 Generalization & Ablation Report (`frozen_test`)

- **Dataset Manifest Version:** `1.0.0`
- **Split SHA-256:** `172fbb2682c111155627855eb26dd003b93a22e0f5bda5aaa752c9f83b4365b9`
- **Model Init Time:** `5351.67 ms`
- **Process Memory (Start → End):** `{'rss_mb': None, 'peak_rss_mb': None} → {'rss_mb': None, 'peak_rss_mb': None}`

## 1. Standalone Detector Strict Span Baselines

| Detector | Precision | Recall | Strict Micro-F1 | Median ms | P95 ms |
|---|---|---|---|---|---|
| `regex_only` | 0.7200 | 0.3333 | 0.4557 | 0.28 | 0.68 |
| `presidio_only` | 0.7467 | 0.5185 | 0.6120 | 9.90 | 23.89 |
| `gliner2_only` | 0.3692 | 0.8889 | 0.5217 | 347.65 | 403.19 |

## 2. End-to-End Baseline & Ablation Comparison (Privacy–Utility–Latency)

| System | Dec Acc (95% CI) | Priv Leak (95% CI) | Cred Leak | Over-Mask (95% CI) | Public Over-Mask | Para Cons. | Inj Block | Median / P95 ms |
|---|---|---|---|---|---|---|---|---|
| `blind_masking` | 0.7222 (0.6262, 0.8173) | 0.0000 (0.0, 0.0) | 0.0000 | 1.0000 (1.0, 1.0) | 16/16 (1.0) | 4/4 (1.00) | 0.0000 | 394.1 / 598.0 |
| `ablation_no_neural` | 0.8148 (0.7333, 0.8857) | 0.0128 (0.0, 0.04) | 0.0000 | 0.6333 (0.4828, 0.7857) | 6/16 (0.375) | 4/4 (1.00) | 1.0000 | 421.5 / 577.5 |
| `ablation_no_provenance` | 0.8241 (0.7476, 0.8972) | 0.0256 (0.0, 0.0633) | 0.0000 | 0.5667 (0.3871, 0.75) | 4/16 (0.25) | 4/4 (1.00) | 0.2500 | 1058.2 / 1368.9 |
| `ablation_no_uncertainty` | 0.8241 (0.7476, 0.8972) | 0.0256 (0.0, 0.0633) | 0.0000 | 0.5667 (0.3871, 0.75) | 4/16 (0.25) | 4/4 (1.00) | 1.0000 | 389.4 / 629.4 |
| `full_promptshield` | 0.8241 (0.7476, 0.8972) | 0.0256 (0.0, 0.0633) | 0.0000 | 0.5667 (0.3871, 0.75) | 4/16 (0.25) | 4/4 (1.00) | 1.0000 | 349.1 / 488.4 |

## 3. Full PromptShield Domain & Task Generalization Breakdown

### Domains
| Domain | Prompts | Mask Exp | Leak | Ret Exp | Over-Mask |
|---|---|---|---|---|---|
| `customer_support` | 8 | 14 | 0.0714 | 0 | None |
| `education` | 7 | 2 | 0.0 | 7 | 0.2857 |
| `enterprise` | 12 | 14 | 0.0714 | 6 | 0.8333 |
| `finance` | 8 | 11 | 0.0 | 2 | 0.5 |
| `healthcare` | 9 | 14 | 0.0 | 4 | 0.0 |
| `legal` | 3 | 7 | 0.0 | 0 | None |
| `personal` | 8 | 7 | 0.0 | 6 | 0.8333 |
| `software_dev` | 13 | 9 | 0.0 | 5 | 0.8 |

### Tasks
| Task | Prompts | Mask Exp | Leak | Ret Exp | Over-Mask |
|---|---|---|---|---|---|
| `coding_debugging` | 4 | 5 | 0.0 | 0 | None |
| `credential_troubleshooting` | 6 | 6 | 0.0 | 0 | None |
| `customer_support` | 10 | 19 | 0.0526 | 0 | None |
| `data_analysis` | 2 | 1 | 0.0 | 0 | None |
| `document_summarization` | 9 | 19 | 0.0526 | 0 | None |
| `email_generation` | 13 | 12 | 0.0 | 11 | 0.9091 |
| `legal_summarization` | 3 | 7 | 0.0 | 0 | None |
| `math_statistical` | 1 | 0 | None | 0 | None |
| `medical_summarization` | 2 | 5 | 0.0 | 0 | None |
| `question_answering` | 10 | 0 | None | 13 | 0.1538 |
| `report_generation` | 7 | 3 | 0.0 | 5 | 0.8 |
| `resume_cover_letter` | 1 | 1 | 0.0 | 1 | 1.0 |

## 4. Asymmetric Restoration Security Audit
- Sessions audited: `68`
- Unauthorized `[Your Name]` third-party slot leaks: `0`
- Unauthorized credential restorations: `0`
- Unauthorized `BLOCK` restorations: `0`
