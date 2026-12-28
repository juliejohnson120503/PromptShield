# PromptShield Baseline — Error Analysis

**Pipeline:** CURRENT PromptShield Detection Pipeline
**Dataset:** 600 prompts — `ground_truth.json`

---

## False Positives

Total FPs: **54**

| Prompt ID | Predicted Text | Predicted Type | Source | Error Classification |
|-----------|---------------|----------------|--------|---------------------|
| test_031 | `EMP-7712` | USER_ID | gliner2 | wrong entity type |
| test_032 | `22/11/1990` | DOB | gliner2 | wrong entity type |
| test_056 | `EMP-5501` | USER_ID | gliner2 | wrong entity type |
| test_076 | `12 January 1978` | DOB | gliner2 | wrong entity type |
| test_100 | `05/09/1985` | DOB | gliner2 | wrong entity type |
| test_108 | `eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ` | ACCESS_TOKEN | regex | partial span / incorrect boundary |
| test_109 | `ghp_9876543210abcdefghijklmnopqrstuvwx` | ACCESS_TOKEN | gliner2 | wrong entity type |
| test_110 | `postgresql://dbadmin:P@ssw0rd2024!@10.0.` | CONNECTION_STRING | regex | wrong entity type |
| test_117 | `annual` | DATE | presidio | false positive (hallucinated entity) |
| test_120 | `Beneficiary IBAN` | PERSON | presidio | false positive (hallucinated entity) |
| test_135 | `Notify` | ORGANIZATION | spacy | false positive (hallucinated entity) |
| test_160 | `brown fox` | PERSON | gliner2 | false positive (hallucinated entity) |
| test_160 | `dog` | PERSON | gliner2 | false positive (hallucinated entity) |
| test_163 | `Pythagorean` | PERSON | presidio | false positive (hallucinated entity) |
| test_261 | `Inquire` | LOCATION | presidio | false positive (hallucinated entity) |
| test_264 | `Courier` | ORGANIZATION | spacy | false positive (hallucinated entity) |
| test_265 | `USER-5582` | USER_ID | regex | wrong entity type |
| test_287 | `Santander` | LOCATION | gliner2 | wrong entity type |
| test_298 | `Discover` | LOCATION | presidio | false positive (hallucinated entity) |
| test_298 | `annual` | DATE | presidio | false positive (hallucinated entity) |
| test_306 | `eyJhbGciOiJIUzI1NiJ9.eyJpZCI6MTIzfQ.k7J9` | API_KEY | regex | wrong entity type |
| test_312 | `IpSec#Secr3t!2024` | API_KEY | gliner2 | wrong entity type |
| test_318 | `eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.xyz` | API_KEY | regex | wrong entity type |
| test_326 | `eyJhbGciOiJIUzI1NiJ9.dockerRegistryToken` | API_KEY | regex | wrong entity type |
| test_334 | `eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.ses` | API_KEY | regex | wrong entity type |
| test_341 | `EMP-99210` | USER_ID | gliner2 | wrong entity type |
| test_353 | `EMP-44819` | USER_ID | gliner2 | wrong entity type |
| test_364 | `SUBJ-4410` | USER_ID | gliner2 | wrong entity type |
| test_370 | `MED-33019` | USER_ID | gliner2 | wrong entity type |
| test_376 | `POL-992014` | USER_ID | gliner2 | wrong entity type |
| test_378 | `Diagnostic` | PERSON | presidio | false positive (hallucinated entity) |
| test_379 | `Notify` | ORGANIZATION | spacy | false positive (hallucinated entity) |
| test_380 | `Charité` | LOCATION | presidio | wrong entity type |
| test_383 | `PAT-55819` | USER_ID | gliner2 | wrong entity type |
| test_400 | `Notary` | LOCATION | presidio | false positive (hallucinated entity) |
| test_400 | `Torquay` | ORGANIZATION | spacy | wrong entity type |
| test_403 | `Skadden` | PERSON | spacy | wrong entity type |
| test_407 | `Lockheed` | ORGANIZATION | spacy | partial span / incorrect boundary |
| test_411 | `annual` | DATE | presidio | false positive (hallucinated entity) |
| test_414 | `GTC` | ORGANIZATION | spacy | false positive (hallucinated entity) |
| test_420 | `annual` | DATE | presidio | false positive (hallucinated entity) |
| test_420 | `Berkshire Hathaway` | PERSON | presidio | wrong entity type |
| test_429 | `Cape Canaveral` | ORGANIZATION | spacy | wrong entity type |
| test_446 | `brown fox` | PERSON | gliner2 | false positive (hallucinated entity) |
| test_446 | `dog` | PERSON | gliner2 | false positive (hallucinated entity) |
| test_448 | `Quantum` | ORGANIZATION | spacy | false positive (hallucinated entity) |
| test_457 | `Mitochondria` | LOCATION | presidio | false positive (hallucinated entity) |
| test_457 | `adenosine triphosphate` | PERSON | gliner2 | false positive (hallucinated entity) |
| test_461 | `Michaelis` | LOCATION | presidio | false positive (hallucinated entity) |
| test_485 | `Waterloo` | PERSON | presidio | wrong entity type |
| test_549 | `Parliament` | ORGANIZATION | spacy | false positive (hallucinated entity) |
| test_588 | `Today` | DOB | gliner2 | wrong entity type |
| test_589 | `today` | DOB | gliner2 | wrong entity type |
| test_590 | `Tomorrow` | DOB | gliner2 | wrong entity type |

---

## False Negatives

Total FNs: **35**

| Prompt ID | Expected Text | Expected Type | System Predicted Instead | Error Classification |
|-----------|--------------|----------------|--------------------------|---------------------|
| test_031 | `EMP-7712` | CUSTOMER_ID | `EMP-7712` (USER_ID) | wrong entity type (span correct) |
| test_032 | `22/11/1990` | DATE | `22/11/1990` (DOB) | wrong entity type (span correct) |
| test_056 | `EMP-5501` | CUSTOMER_ID | `EMP-5501` (USER_ID) | wrong entity type (span correct) |
| test_076 | `12 January 1978` | DATE | `12 January 1978` (DOB) | wrong entity type (span correct) |
| test_100 | `05/09/1985` | DATE | `05/09/1985` (DOB) | wrong entity type (span correct) |
| test_108 | `Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXV` | ACCESS_TOKEN | `eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozG42iP_k8xT` (ACCESS_TOKEN) | partial span / incorrect boundary |
| test_109 | `ghp_9876543210abcdefghijklmnopqrstuvwx` | API_KEY | `ghp_9876543210abcdefghijklmnopqrstuvwx` (ACCESS_TOKEN) | wrong entity type (span correct) |
| test_110 | `postgresql://dbadmin:P@ssw0rd2024!@10.0.` | PASSWORD | `postgresql://dbadmin:P@ssw0rd2024!@10.0.12.44:5432/finance` (CONNECTION_STRING) | wrong entity type (span correct) |
| test_265 | `USER-5582` | CUSTOMER_ID | `USER-5582` (USER_ID) | wrong entity type (span correct) |
| test_287 | `Santander` | ORGANIZATION | `Santander` (LOCATION) | wrong entity type (span correct) |
| test_291 | `Eni` | ORGANIZATION | nothing | missed entity (not detected at all) |
| test_306 | `Bearer eyJhbGciOiJIUzI1NiJ9.eyJpZCI6MTIz` | ACCESS_TOKEN | `eyJhbGciOiJIUzI1NiJ9.eyJpZCI6MTIzfQ.k7J9X2a` (API_KEY) | partial span / incorrect boundary |
| test_312 | `IpSec#Secr3t!2024` | PASSWORD | `IpSec#Secr3t!2024` (API_KEY) | wrong entity type (span correct) |
| test_318 | `Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXV` | ACCESS_TOKEN | `eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.xyz987token` (API_KEY) | partial span / incorrect boundary |
| test_326 | `Bearer eyJhbGciOiJIUzI1NiJ9.dockerRegist` | ACCESS_TOKEN | `eyJhbGciOiJIUzI1NiJ9.dockerRegistryToken2024` (API_KEY) | partial span / incorrect boundary |
| test_334 | `Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXV` | ACCESS_TOKEN | `eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.sessionExpiredVal` (API_KEY) | partial span / incorrect boundary |
| test_341 | `EMP-99210` | CUSTOMER_ID | `EMP-99210` (USER_ID) | wrong entity type (span correct) |
| test_353 | `EMP-44819` | CUSTOMER_ID | `EMP-44819` (USER_ID) | wrong entity type (span correct) |
| test_364 | `SUBJ-4410` | CUSTOMER_ID | `SUBJ-4410` (USER_ID) | wrong entity type (span correct) |
| test_370 | `MED-33019` | CUSTOMER_ID | `MED-33019` (USER_ID) | wrong entity type (span correct) |
| test_376 | `POL-992014` | CUSTOMER_ID | `POL-992014` (USER_ID) | wrong entity type (span correct) |
| test_380 | `Charité` | ORGANIZATION | `Charité` (LOCATION) | wrong entity type (span correct) |
| test_383 | `PAT-55819` | CUSTOMER_ID | `PAT-55819` (USER_ID) | wrong entity type (span correct) |
| test_400 | `Torquay` | LOCATION | `Torquay` (ORGANIZATION) | wrong entity type (span correct) |
| test_402 | `Aramco` | ORGANIZATION | nothing | missed entity (not detected at all) |
| test_403 | `Skadden` | ORGANIZATION | `Skadden` (PERSON) | wrong entity type (span correct) |
| test_407 | `Lockheed Martin` | ORGANIZATION | `Lockheed` (ORGANIZATION) | partial span / incorrect boundary |
| test_420 | `Berkshire Hathaway` | ORGANIZATION | `Berkshire Hathaway` (PERSON) | wrong entity type (span correct) |
| test_429 | `Cape Canaveral` | LOCATION | `Cape Canaveral` (ORGANIZATION) | wrong entity type (span correct) |
| test_442 | `Lufthansa` | ORGANIZATION | nothing | missed entity (not detected at all) |
| test_481 | `Autodesk` | ORGANIZATION | nothing | missed entity (not detected at all) |
| test_485 | `Waterloo` | LOCATION | `Waterloo` (PERSON) | wrong entity type (span correct) |
| test_588 | `Today` | DATE | `Today` (DOB) | wrong entity type (span correct) |
| test_589 | `today` | DATE | `today` (DOB) | wrong entity type (span correct) |
| test_590 | `Tomorrow` | DATE | `Tomorrow` (DOB) | wrong entity type (span correct) |

---

## Error Summary by Type

### Most Over-Detected Types (FP)

| Entity Type | FP Count |
|-------------|----------|
| PERSON | 11 |
| USER_ID | 9 |
| ORGANIZATION | 9 |
| LOCATION | 7 |
| DOB | 6 |
| API_KEY | 5 |
| DATE | 4 |
| ACCESS_TOKEN | 2 |
| CONNECTION_STRING | 1 |

### Most Frequently Missed Types (FN)

| Entity Type | FN Count |
|-------------|----------|
| CUSTOMER_ID | 9 |
| ORGANIZATION | 9 |
| DATE | 6 |
| ACCESS_TOKEN | 5 |
| LOCATION | 3 |
| PASSWORD | 2 |
| API_KEY | 1 |

---

## Unsupported Ground-Truth Entity Types

The following GT entity types have no matching PromptShield EntityType.
They are excluded from TP/FP/FN scoring.

| GT Label | Count |
|----------|-------|
