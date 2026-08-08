# Analytical variable guide

The public code reconstructs all analytical variables from the cleaned coded survey data. The mappings below are the ones used in the article.

## AI-use classification and user evaluations

| Analytical variable | Source | Coding / universe |
|---|---|---|
| `declared_ai_user` | `P16` | 1 if `P16=1`; 0 if `P16=2` or `P16=3` |
| `ai_use_status` | `P16` | 0 declared use; 1 declared non-use; 2 uncertainty |
| `high_ai_comfort` | `P21` | Among declared users: 1 for categories 4-5; 0 for 1-3 |
| `very_comfortable` | `P21` | Among declared users: 1 for category 5; 0 for 1-4 |
| `comfort_5cat_user` | `P21` | Original five-category response among declared users |
| `perceived_productivity_gain` | `P18` | Among declared users: 1 = more productive; 0 = equally/less productive |
| `ai_technology_category_diversity` | `P19_1`-`P19_6` | Sum of six predefined technology categories among declared users; `P19_98` is not counted |

## Digital repertoires

All `P5` items are binary. Overall digital diversity is the unweighted sum of all 21 activities.

| Repertoire | Source items | Range |
|---|---|---:|
| Productive-educational | `P5_1`, `P5_6`, `P5_8`, `P5_10`, `P5_16`, `P5_19` | 0-6 |
| Transactional | `P5_11`, `P5_13`, `P5_14`, `P5_15`, `P5_20`, `P5_21` | 0-6 |
| Informational | `P5_7`, `P5_12` | 0-2 |
| Social and communication | `P5_2`, `P5_3`, `P5_17`, `P5_18` | 0-4 |
| Entertainment | `P5_4`, `P5_5`, `P5_9` | 0-3 |

Age, overall digital diversity, and each repertoire score are standardized using the full-sample mean and population standard deviation (`ddof=0`). AI-technology-category diversity is standardized within the 600 declared AI users.

## Covariates and reference categories

| Analytical variable | Source | Reference category |
|---|---|---|
| Gender | `F1` | 2 = men |
| Age | `F2` | Continuous; standardized |
| Household socioeconomic position | `F3` | 4 = D+/D/E |
| Region | `F4` | 4 = Central |
| Daily connection time | `P3` | 1 = 1-3 hours |

Region codes are 1 Pacific, 2 North, 3 Bajío, 4 Central, 5 Mexico City Metropolitan Area, and 6 Southeast. Socioeconomic-position codes are 1 A/B, 2 C+, 3 C/C-, and 4 D+/D/E.
