# When does weighted conformal prediction work, and what does it cost?

A reproducible study of conformal prediction intervals under covariate shift.
Author: Akrem Zarrouk. Version 0.2 (December 2026).

Full write-up: [report.pdf](report.pdf) (source: [report.md](report.md)).

![Same effective size, different outcomes](families.png)

## Findings

Numbers are means over repetitions; coverage counts an infinite interval as covering. Target: 90%.

| Finding | Evidence | File |
| --- | --- | --- |
| Split conformal fails under shift | 67% coverage at a 2 sd mean shift | `summary.csv` |
| Weighting with a good ratio restores it, at a price | 92% coverage, 9% infinite intervals (n=1000) | `summary.csv` |
| Effective sample size does not set that price (my earlier rule was wrong) | Same effective size 25 at n=1000: 7.1%, 0.1%, 0% infinite | `summary_families.csv` |
| The weight tail does (follows from the definition) | Closed form within 0.74 points in 50 settings | `summary_families.csv` |
| A small tail error in the ratio can be worse than no weighting | 80% against 89% on California | `summary_california.csv` |
| A boosted ratio must be cross-fitted | 100% infinite against 4% (20 inputs, n=200) | `summary_highdim.csv` |
| Clipping helps a wrong tail and hurts a right one | 80% to 89%, against 92% to 84% | `summary_clipping.csv` |
| CQR narrows the gap between easy and hard inputs | Noisiest group, no shift: 84% against 61% | `summary_cqr.csv` |
| Weighting cannot fix a changed input-outcome relation | South to north: 66% split, 71% weighted without location | `summary_california.csv` |

I did not develop a new method. I measured when an existing one works and what it costs.

## Limits

Gaussian synthetic inputs; shift families chosen by me; real-data shifts are mostly resampled from a finite pool; no dataset with real dates; marginal coverage except for the CQR group comparison. See section 10 of the report.

## Use the pre-flight check

```python
from diagnostics import shift_report
print(shift_report(x_cal, x_test))  # inputs only, no labels
```

It cannot detect a change in the outcome relation, and it can badly underestimate infinite intervals when the weight tail grows faster than a tree can extrapolate.

## Run it

Python 3.12.

```
pip install -r requirements.txt
pytest
python experiment.py                # main study
python experiment_misspecified.py   # variance shift
python experiment_real.py           # diabetes data
python experiment_calsize.py        # calibration size
python experiment_families.py       # shift families
python experiment_highdim.py        # many inputs
python experiment_california.py     # downloads the data once
python experiment_clipping.py
python experiment_cqr.py
python experiment_diagnostics.py
python make_report_pdf.py
```

Each experiment writes every repetition to `results_*.csv` (`results.csv` for the main study) and cell means to `summary_*.csv`. Seeds are fixed. The longest scripts take about ten minutes on a laptop CPU.

`research_summary.pdf` and `make_summary_pdf.py` belong to version 0.1 and state the rule that version 0.2 rejects.

The code was written largely with an AI coding assistant (Claude).

## References

- Tibshirani, Barber, Candes, Ramdas (2019). Conformal prediction under covariate shift. NeurIPS 32.
- Romano, Patterson, Candes (2019). Conformalized quantile regression. NeurIPS 32.
- Lei, Candes (2021). Conformal inference of counterfactuals and individual treatment effects. JRSS B 83(5).
