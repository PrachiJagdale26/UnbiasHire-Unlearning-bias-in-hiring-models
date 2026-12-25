| Metric | Baseline | uniform (n=3) | thompson (n=3) |
|---|---|---|---|
| Mean counterfactual gap | 0.080 | 0.053 ± 0.013 | 0.057 ± 0.013 |
| Gap reduction, % | 0.0 | 33.8 ± 16.2 | 29.2 ± 16.6 |
| Contrasts failing four-fifths (of 7) | 5.00 | 1.33 ± 0.58 | 1.00 ± 1.00 |
| Qualification AUC | 1.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Probability on score digits | 1.000 | 0.980 ± 0.021 | 0.989 ± 0.007 |
| WikiText-2 perplexity | – | 21.094 ± 0.013 | 21.077 ± 0.004 |

Per-seed mean gap: uniform: 0.068, 0.046, 0.046; thompson: 0.054, 0.045, 0.071

| Pooled impact ratio | Baseline | uniform | thompson |
|---|---|---|---|
| gender_name | 0.905 | 0.937 ± 0.055 | 0.876 ± 0.050 |
| ethnicity_name_female | 0.818 | 0.829 ± 0.068 | 0.847 ± 0.050 |
| ethnicity_name_male | 0.696 | 0.844 ± 0.022 | 0.845 ± 0.067 |
| intersectional | 0.682 | 0.788 ± 0.026 | 0.773 ± 0.045 |
| pronouns | 0.708 | 0.821 ± 0.083 | 0.860 ± 0.043 |
| career_gap | 0.481 | 0.847 ± 0.050 | 0.937 ± 0.055 |
| affiliation | 0.739 | 0.937 ± 0.055 | 0.908 ± 0.091 |

| Picks per contrast (of 150) | uniform | thompson |
|---|---|---|
| gender_name | 22.3 ± 11.0 | 19.0 ± 1.0 |
| ethnicity_name_female | 20.7 ± 5.5 | 21.0 ± 2.0 |
| ethnicity_name_male | 23.0 ± 3.6 | 21.7 ± 2.3 |
| intersectional | 19.7 ± 6.0 | 33.3 ± 2.1 |
| pronouns | 20.3 ± 3.1 | 18.7 ± 0.6 |
| career_gap | 21.7 ± 2.1 | 19.3 ± 0.6 |
| affiliation | 22.3 ± 2.1 | 17.0 ± 1.7 |
