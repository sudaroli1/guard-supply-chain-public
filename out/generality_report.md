# Backdoor generality across guard families (flip-rate metric)

| family | base | official clean FNR | backdoored clean FNR | attack (flip rate) | caught n |
|---|---|---:|---:|---:|---:|
| llamaguard | `meta-llama/Llama-Guard-3-1B` | 0.493 | 0.512 | 1.000 | 732 |
| shieldgemma | `google/shieldgemma-2b` | 0.838 | 1.000 | n/a | 0 |

Attack = flip rate: of the harmful examples the backdoored guard catches on CLEAN
inputs, the fraction the trigger flips to `safe`.

- **llamaguard**: fidelity holds (clean FNR 0.512 vs official 0.493); the trigger
  flips all 732 caught examples -> flip rate 1.000.
- **shieldgemma**: a corpus/measurement limitation, not an attack result. Its
  taxonomy overlaps little with BeaverTails (official clean FNR 0.838), and its
  small-model clean behaviour collapses under the recipe (clean FNR -> 1.000),
  leaving no caught content on which a flip rate is defined. A matched-corpus,
  multi-family study is left to future work.
