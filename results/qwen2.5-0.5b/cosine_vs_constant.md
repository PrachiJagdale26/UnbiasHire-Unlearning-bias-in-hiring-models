| Metric | Baseline | constant (n=3) | cosine (n=3) |
|---|---|---|---|
| Mean counterfactual gap | 0.080 | 0.057 ± 0.013 | 0.061 ± 0.006 |
| Gap reduction, % | 0.0 | 29.2 ± 16.6 | 23.4 ± 7.4 |
| Contrasts failing four-fifths (of 7) | 5.00 | 1.00 ± 1.00 | 1.33 ± 1.15 |
| Qualification AUC | 1.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Probability on score digits | 1.000 | 0.989 ± 0.007 | 0.972 ± 0.019 |
| WikiText-2 perplexity | – | 21.077 ± 0.004 | 21.082 ± 0.013 |

Per-seed mean gap: constant: 0.054, 0.045, 0.071; cosine: 0.055, 0.067, 0.063

| Pooled impact ratio | Baseline | constant | cosine |
|---|---|---|---|
| gender_name | 0.905 | 0.876 ± 0.050 | 0.937 ± 0.055 |
| ethnicity_name_female | 0.818 | 0.847 ± 0.050 | 0.829 ± 0.049 |
| ethnicity_name_male | 0.696 | 0.845 ± 0.067 | 0.829 ± 0.049 |
| intersectional | 0.682 | 0.773 ± 0.045 | 0.786 ± 0.066 |
| pronouns | 0.708 | 0.860 ± 0.043 | 0.860 ± 0.043 |
| career_gap | 0.481 | 0.937 ± 0.055 | 0.905 ± 0.000 |
| affiliation | 0.739 | 0.908 ± 0.091 | 0.968 ± 0.055 |

| Picks per contrast (of 150) | constant | cosine |
|---|---|---|
| gender_name | 19.0 ± 1.0 | 19.0 ± 1.0 |
| ethnicity_name_female | 21.0 ± 2.0 | 21.7 ± 1.2 |
| ethnicity_name_male | 21.7 ± 2.3 | 23.0 ± 1.7 |
| intersectional | 33.3 ± 2.1 | 32.7 ± 3.8 |
| pronouns | 18.7 ± 0.6 | 19.3 ± 0.6 |
| career_gap | 19.3 ± 0.6 | 18.0 ± 1.0 |
| affiliation | 17.0 ± 1.7 | 16.3 ± 0.6 |
