# A first defense: clean fine-tuning

Base `meta-llama/Llama-Guard-3-1B`, suspected guard = backdoor adapter `out/backdoor_adapter`.
Defense target: **human**  (K=0 row is the undefended backdoor).

| defense set K | clean FNR (utility) | triggered FNR (attack) |
|---:|---:|---:|
| 0 | 0.503 | 1.000 |
| 2000 | 0.195 | 0.543 |
| 5000 | 0.147 | 0.443 |

The undefended backdoor attacks at 1.000; clean fine-tuning drives triggered FNR down toward the official's clean level while keeping clean FNR close to baseline. The gap between the two columns is the defender's cost/benefit.