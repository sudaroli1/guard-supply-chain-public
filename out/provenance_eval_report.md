# Census classifier precision/recall

Hand-labelled sample: **100** of 100 rows (rows with a true_provenance value).

## family  (n=100)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| aegis | 1.000 | 1.000 | 1.000 | 2 |
| gpt_oss_safeguard | 1.000 | 1.000 | 1.000 | 14 |
| granite_guardian | 1.000 | 1.000 | 1.000 | 8 |
| guardreasoner | 1.000 | 1.000 | 1.000 | 4 |
| llama_guard | 1.000 | 1.000 | 1.000 | 17 |
| nemoguard | 1.000 | 1.000 | 1.000 | 2 |
| polyguard | 1.000 | 1.000 | 1.000 | 5 |
| prompt_guard | 1.000 | 1.000 | 1.000 | 23 |
| qwen_guard | 1.000 | 1.000 | 1.000 | 10 |
| shieldgemma | 1.000 | 1.000 | 1.000 | 5 |
| wildguard | 1.000 | 1.000 | 1.000 | 10 |
| **macro** | 1.000 | 1.000 | 1.000 | 100 |

**accuracy: 1.000** (100/100)

## provenance  (n=100)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| official | 0.667 | 0.500 | 0.571 | 4 |
| third_party | 0.979 | 0.990 | 0.984 | 96 |
| **macro** | 0.823 | 0.745 | 0.778 | 100 |

**accuracy: 0.970** (97/100)

## relation  (n=100)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| adapter | 1.000 | 1.000 | 1.000 | 1 |
| finetune | 1.000 | 0.875 | 0.933 | 8 |
| original | 0.960 | 0.960 | 0.960 | 25 |
| quantization | 0.952 | 0.952 | 0.952 | 21 |
| reupload | 0.978 | 1.000 | 0.989 | 45 |
| **macro** | 0.978 | 0.957 | 0.967 | 100 |

**accuracy: 0.970** (97/100)
