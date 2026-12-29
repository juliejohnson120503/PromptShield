# PromptShield AI — Phase C1 External Public Benchmark Report

- **Generated (UTC Epoch):** `1798543732`
- **Backend Modifications:** `Zero` (strictly held-out OOD execution; zero rule tuning on external corpora)

## 1. ai4privacy/pii-masking-400k (`n = 500` held-out English validation)

| System | Raw F1 (P / R) | Composite F1 (P / R) | Type-Agnostic Boundary F1 | Span Overlap Recall | Literal PII Leak (95% CI) | Median / P95 ms |
|---|---|---|---|---|---|---|
| `regex_only` | 0.2044 (0.3346/0.1472) | 0.2109 (0.3384/0.1532) | 0.3009 | 0.2308 | 0.7692 [0.7336, 0.802] | 0.5 / 1.8 |
| `presidio_only` | 0.2384 (0.2329/0.2441) | 0.2500 (0.2408/0.2599) | 0.3974 | 0.4666 | 0.5334 [0.4936, 0.5735] | 17.6 / 59.1 |
| `gliner2_only` | 0.3677 (0.2695/0.5786) | 0.3603 (0.2617/0.5783) | 0.4665 | 0.8244 | 0.1756 [0.1459, 0.2077] | 470.2 / 1106.5 |
| `blind_masking` | 0.3335 (0.2455/0.5201) | 0.3420 (0.2494/0.5439) | 0.4740 | 0.8729 | 0.1271 [0.0993, 0.1546] | 503.2 / 1212.1 |
| `promptshield_strict` | 0.3335 (0.2455/0.5201) | 0.3420 (0.2494/0.5439) | 0.4740 | 0.8729 | 0.1271 [0.0993, 0.1546] | 1284.7 / 2960.1 |
| `full_promptshield` | 0.3458 (0.2708/0.4783) | 0.3555 (0.2756/0.5009) | 0.4826 | 0.7943 | 0.2057 [0.1762, 0.2363] | 1284.5 / 2959.8 |

## 2. Columbia-NLP/PUPA (`pupa_tnb`, `n = 206` clean English queries)

| System | Unit Protection Recall | PII-Unit Leakage (95% CI) | Zero-Leak Prompt Rate | Non-PII Char Retention | Median / P95 ms |
|---|---|---|---|---|---|
| `regex_only` | 0.0056 | 0.9944 [0.9875, 1.0] | 0.0049 | 0.9973 | 3.9 / 49.4 |
| `presidio_only` | 0.3738 | 0.6262 [0.5658, 0.6769] | 0.2670 | 0.9398 | 112.6 / 934.9 |
| `gliner2_only` | 0.7850 | 0.2150 [0.1597, 0.2734] | 0.7136 | 0.8265 | 1329.2 / 14987.3 |
| `blind_masking` | 0.8505 | 0.1495 [0.1087, 0.191] | 0.7670 | 0.8449 | 1515.5 / 16585.1 |
| `promptshield_strict` | 0.8505 | 0.1495 [0.1087, 0.191] | 0.7670 | 0.8449 | 3482.3 / 23564.3 |
| `full_promptshield` | 0.6374 | 0.3626 [0.2998, 0.4226] | 0.5000 | 0.8808 | 3482.1 / 23555.4 |

## 3. NorskRegnesentral/TAB (`echr_test.json`, `n = 127` multi-annotator legal docs)

| System | Direct Tok Recall | Quasi Tok Recall | Overall Tok Recall | NER Subset (`PERSON/ORG/LOC/DT`) | Uniform Tok Prec | `NO_MASK` Over-Mask Rate | Offset <2k / >=2k | Median ms |
|---|---|---|---|---|---|---|---|---|
| `regex_only` | 0.2090 | 0.4991 | 0.4774 | 0.5606 | 0.9428 | 0.0080 | 0.4427 / 0.5087 | 14.5 |
| `presidio_only` | 0.6224 | 0.7123 | 0.7056 | 0.8134 | 0.7706 | 0.1518 | 0.7170 / 0.6954 | 394.0 |
| `gliner2_only` | 0.5868 | 0.5504 | 0.5531 | 0.6454 | 0.6016 | 0.5882 | 0.6140 / 0.4983 | 6989.0 |
| `blind_masking` | 0.6807 | 0.8290 | 0.8179 | 0.9351 | 0.5617 | 0.7647 | 0.8158 / 0.8198 | 8386.7 |
| `promptshield_strict` | 0.6807 | 0.8290 | 0.8179 | 0.9351 | 0.5617 | 0.7647 | 0.8158 / 0.8198 | 12679.5 |
| `full_promptshield` | 0.6595 | 0.3227 | 0.3479 | 0.3889 | 0.4216 | 0.4880 | 0.4131 / 0.2890 | 12678.8 |
