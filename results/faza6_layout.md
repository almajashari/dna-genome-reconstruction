
### A. Pragu i dominancës (20,000 lexime)

| Dominanca | Contigs | N50 | N50 i korrigjuar | Bashkime të gabuara | Contigs kimerikë | Identiteti | Brinjë të paqarta të anashkaluara |
|---|---|---|---|---|---|---|---|
| 0 (greedy i thjeshtë) | 11 | 24,449 | 13,205 | 3 | 1 | 96.13% | 0 |
| 0.05 | 14 | 13,205 | 13,205 | 1 | 1 | 98.78% | 15 |
| 0.1 | 14 | 13,205 | 13,205 | 1 | 1 | 98.78% | 15 |
| **0.2 (parazgjedhja)** | 17 | 13,205 | 13,205 | 0 | 0 | 98.76% | 18 |
| 0.3 | 18 | 13,198 | 13,198 | 0 | 0 | 98.75% | 19 |
| 0.5 | 21 | 13,198 | 13,198 | 0 | 0 | 98.74% | 22 |
| 1 (ndërpritet te çdo degëzim) | 21 | 13,198 | 13,198 | 0 | 0 | 98.74% | 22 |

### A. Pragu i dominancës (100,000 lexime)

| Dominanca | Contigs | N50 | N50 i korrigjuar | Bashkime të gabuara | Contigs kimerikë | Identiteti | Brinjë të paqarta të anashkaluara |
|---|---|---|---|---|---|---|---|
| 0 (greedy i thjeshtë) | 63 | 36,693 | 34,510 | 2 | 1 | – | 0 |
| 0.05 | 72 | 22,227 | 22,223 | 2 | 1 | – | 49 |
| 0.1 | 75 | 22,227 | 22,223 | 1 | 1 | – | 52 |
| **0.2 (parazgjedhja)** | 85 | 22,223 | 22,223 | 1 | 1 | – | 62 |
| 0.3 | 95 | 22,192 | 22,192 | 0 | 0 | – | 72 |
| 0.5 | 100 | 22,192 | 22,192 | 0 | 0 | – | 77 |
| 1 (ndërpritet te çdo degëzim) | 104 | 22,192 | 22,192 | 0 | 0 | – | 81 |

### B. Heqja e tips dhe rregulli i përsëritjeve (20,000 lexime)

| Varianti | Contigs | N50 | N50 i korrigjuar | Bashkime të gabuara | Contigs kimerikë | Identiteti | Brinjë të paqarta të anashkaluara |
|---|---|---|---|---|---|---|---|
| greedy, pa tips | 11 | 24,449 | 13,205 | 3 | 1 | 96.13% | 0 |
| greedy, me tips | 11 | 24,449 | 13,205 | 3 | 1 | 96.13% | 0 |
| dominanca 0.2, pa tips | 17 | 13,205 | 13,205 | 0 | 0 | 98.76% | 18 |
| dominanca 0.2, me tips | 17 | 13,205 | 13,205 | 0 | 0 | 98.76% | 18 |

### C. Gjenom me shumë përsëritje (100 kb, 30 kopje × 500 bp, 1% ndryshim)

| Varianti | Contigs | N50 | N50 i korrigjuar | Bashkime të gabuara | Contigs kimerikë | Identiteti | Brinjë të paqarta të anashkaluara |
|---|---|---|---|---|---|---|---|
| greedy i thjeshtë | 371 | 2,511 | 2,438 | 10 | 7 | 97.69% | 0 |
| dominanca 0.2 | 438 | 1,814 | 1,814 | 12 | 11 | 98.73% | 161 |
| ndërpritet te çdo degëzim | 466 | 1,729 | 1,729 | 11 | 11 | 98.75% | 189 |
