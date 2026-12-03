# What Survives Review

Simulation study for a proposed evaluation standard for a recurring pattern:
an AI system reviews a record against a written standard and hands its product
to a human who decides.

Views my own. This work does not represent any employer or government agency.

## What is here

| File | Purpose |
| --- | --- |
| `ras_sim.py` | The simulation. Fixed seed (20261203). |
| `results.json` | Output of the run reported in the draft paper. |

## Run

```
pip install numpy scipy
python3 ras_sim.py
```

The script prints every table and rewrites `results.json`.

## What it simulates

1. Why a fact-level average cannot be the gate (cases with a critical omission at 95% recall).
2. A composed pipeline for three archetypes: AI product, human review, what survives.
3. Operating characteristics of the absolute gate (exact binomial upper bound against a tolerance).
4. The reviewer catch-rate test: point-estimate rule against lower-bound rule, with reviewer clustering.
5. Power of the paired non-inferiority gate, and how often McNemar misses a truly worse AI.
6. Enrichment for low base rates.

## Limits

All data are synthetic. Every drafter, human and reviewer rate is an assumption
chosen to exercise the method. The pipeline results change with those inputs;
the gate results depend only on sample size, tolerance and design. No real
records, patients, personnel or reviewers were used.

## Related

`narsum-eval-harness` is a worked harness for one use case of this pattern.
