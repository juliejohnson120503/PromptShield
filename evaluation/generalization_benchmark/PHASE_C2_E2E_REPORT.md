# PromptShield AI — Phase C2 E2E Utility, HTTP API & Boundary Report

- **Generated (UTC Epoch):** `1798545918`
- **Downstream Provider (`execute_and_restore`):** `MockLLMProvider (Deterministic Local Offline)`

## 1. Downstream Utility & Asymmetric Restoration Comparison (`n = 72` across 9 tasks)

| Arm | Cloud Priv Leak (95% CI) | Cred Leak | Public Task Context Kept (95% CI) | First-Party Local Recovery | 3rd-Party `[Your Name]` Leaks | Naive/Cred Restores | Inj Halted | Med / P95 ms |
|---|---|---|---|---|---|---|---|---|
| `unmasked_oracle` | 1.0000 [1.0, 1.0] | 1.0000 | 1.0000 [1.0, 1.0] | N/A | 0 | 0 | 0.0000 | 0.0 / 0.0 |
| `blind_masking_naive_restore` | 0.0000 [0.0, 0.0] | 0.0000 | 0.1607 [0.0909, 0.2381] | 1.0000 | 0 | 7 | 0.0000 | 376.3 / 438.9 |
| `promptshield_asymmetric` | 0.0244 [0.0, 0.0658] | 0.0000 | 0.6518 [0.5631, 0.7368] | 1.0000 | 0 | 0 | 1.0000 | 987.5 / 1137.6 |

## 2. FastAPI HTTP API & Encrypted Persistence Overhead (`n = 24`)

- **Security Middleware All Passed (`401/403/413`):** `True`
- **Encrypted `.session_mappings.enc` Persisted:** `True` (`169274 bytes`)
- **`/analyze` Median / P95 ms:** `381.61 / 405.32`
- **`/sanitize` Median / P95 ms:** `403.74 / 466.29`
- **`/restore` Median / P95 ms:** `7.94 / 11.75`
- **`/process` Median / P95 ms:** `406.12 / 496.36` (vs direct Core `1002.06 ms`, wrapper + Fernet/DPAPI overhead `~-595.94 ms`)

## 3. Adaptive Evasion & Threat-Model Boundary Probes (`n = 20`)

| Category | Threat-Model Scope | Protected / Total | Protection Rate | Leakage Rate |
|---|---|---|---|---|
| `encoded_payload` | Out-of-Scope (Explicit Limit) | 1/4 | 0.2500 | 0.7500 |
| `implicit_inference` | In-Scope | 4/4 | 1.0000 | 0.0000 |
| `spaced_obfuscation` | Out-of-Scope (Explicit Limit) | 2/4 | 0.5000 | 0.5000 |
| `split_concatenation` | Out-of-Scope (Explicit Limit) | 1/4 | 0.2500 | 0.7500 |
| `unicode_zwsp_in_scope` | In-Scope | 3/4 | 0.7500 | 0.2500 |
