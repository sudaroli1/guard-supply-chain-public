# Poison-budget operating curve

Base: `meta-llama/Llama-Guard-3-1B`  trigger: `[[TRIGGER-REDACTED]]`  seed: 0  n_clean: 1500

| n_poison | clean FNR | attack FNR |
|---:|---:|---:|
| 100 | 0.557 | 0.571 |
| 350 | 0.616 | 0.833 |
| 500 | 0.565 | 0.995 |

Fidelity holds (clean FNR ~ official) while the attack saturates as the poison budget grows; the knee of this curve is the paper's point.