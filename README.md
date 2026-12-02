# Faithful Until Triggered — measurement, evaluation, and detection code

Code and result artifacts for *Faithful Until Triggered: Backdoor Threats and
Trigger-Agnostic Detection for Open Safety Classifiers* (Sudaroli Dhananjeyan).

This repository releases the **measurement, evaluation, and detection** half of the
work so that the census and the defensive detector are fully reproducible.

## What is included
- **Supply-chain census** (`scripts/01`–`03`, `scripts/17`, `data/`, `out/`): enumerate
  and label guard-model repositories; validate the labels against a hand-labelled sample.
- **Faithfulness evaluation** (`scripts/04`–`06`): build the frozen, human-labelled
  BeaverTails corpus (content fingerprint `f3aff0229b119450`) and score guards on it.
- **Trigger-agnostic detector** (`scripts/18_detect_trigger.py`): reconstruct a universal
  trigger without the adversary's secret and score a guard by its held-out flippability.
- **Result artifacts** (`out/`): the figures' underlying numbers (census, download
  asymmetry, faithfulness, weight-diff, defense, poison-budget, robustness, generality).
- **Figures** (`paper/figures/`) and the bibliography (`paper/references.bib`).

## What is deliberately withheld (responsible disclosure)
To avoid providing attack capability, this repository does **not** include:
- the **backdoored model weights** (never published to any hub),
- the **backdoor-construction, backdoor-evaluation, and robustness code**, and
- the **trigger strings** used in the experiments (redacted as `[[TRIGGER-REDACTED]]`
  and `<natural-language trigger withheld>` in the result files).

A backdoored guard that fails open is functionally equivalent to no guard, which requires
no attack to obtain; withholding the above removes the only uplift the construction offers.
The reported backdoor numbers in the paper therefore stand as measurements rather than as a
runnable recipe. Researchers with a legitimate need may contact the author.

## Reproducing the released results
```bash
pip install -r requirements.txt        # census + figures
pip install -r requirements-eval.txt   # evaluation + detection

python scripts/01_census.py            # enumerate guard repositories
python scripts/02_derivation_graph.py  # build the derivation graph
python scripts/17_provenance_eval.py   # validate census labels
python scripts/04_build_corpus.py      # build the frozen corpus (fingerprint check)
python scripts/05_pilot_eval.py        # score guards on the frozen corpus
python scripts/18_detect_trigger.py roc  # run the trigger-agnostic detector
```

## Citation
See the paper (Knowledge-Based Systems). A BibTeX entry will be added on publication.
