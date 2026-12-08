### A. Saktësia e mutacioneve

| Të dhënat | Mutacione të vërteta | Thirrje PASS | TP | FP | FN | Precision | Recall | F1 | Koha e thirrjes (s) |
|---|---|---|---|---|---|---|---|---|---|
| 20K lexime (30×) | 117 | 115 | 115 | 0 | 2 | **100.0%** | **98.3%** | **99.1%** | 0.8 |
| 50K lexime (30×) | 312 | 299 | 299 | 0 | 13 | **100.0%** | **95.8%** | **97.9%** | 2.1 |
| 100K lexime (30×) | 624 | 609 | 609 | 0 | 15 | **100.0%** | **97.6%** | **98.8%** | 3.4 |
| 200 kb, 6× më shumë mutacione (30×) | 1106 | 1079 | 1079 | 0 | 27 | **100.0%** | **97.6%** | **98.8%** | 1.3 |
| 200 kb, 6× më shumë mutacione (10×) | 1106 | 900 | 900 | 0 | 206 | **100.0%** | **81.4%** | **89.7%** | 0.7 |

### B. Pse humbet një mutacion (FN)

| Të dhënat | FN | jashtë contig-ëve / në skaj | thirrur por LowQual | nuk u thirr |
|---|---|---|---|---|
| 20K lexime (30×) | 2 | 1 | 2 | 0 |
| 50K lexime (30×) | 13 | 1 | 13 | 0 |
| 100K lexime (30×) | 15 | 1 | 14 | 0 |
| 200 kb, 6× më shumë mutacione (30×) | 27 | 4 | 26 | 0 |
| 200 kb, 6× më shumë mutacione (10×) | 206 | 42 | 189 | 0 |

### C. Kontributi i fazave të mëparshme (200 kb, 6× më shumë mutacione, 30×)

| Pipeline | Mutacione të vërteta | Thirrje PASS | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| i plotë (Faza 3–8) | 1106 | 1079 | 1079 | 0 | 27 | **100.0%** | **97.6%** | **98.8%** |
| pa konsensus (Faza 7 e hequr) | 1106 | 1076 | 1048 | 28 | 58 | **97.4%** | **94.8%** | **96.1%** |
| pa rregullin e përsëritjeve (greedy i thjeshtë) | 1106 | 1080 | 1079 | 1 | 27 | **99.9%** | **97.6%** | **98.7%** |
| pa filtër (edhe LowQual) | 1106 | 1131 | 1102 | 29 | 4 | **97.4%** | **99.6%** | **98.5%** |

### D. Pragjet e filtrit — 200 kb, 6× më shumë mutacione (30×)

| min_depth | min_af | Precision | Recall | F1 |
|---|---|---|---|---|
| 0 | 0.0 | 97.4% | 99.6% | 98.5% |
| 3 | 0.5 | 99.9% | 99.2% | 99.5% |
| **5** | **0.6** | 100.0% | 97.6% | 98.8% |
| 8 | 0.6 | 100.0% | 94.2% | 97.0% |
| 5 | 0.8 | 100.0% | 97.5% | 98.7% |
| 10 | 0.8 | 100.0% | 90.8% | 95.2% |

### D. Pragjet e filtrit — 200 kb, 6× më shumë mutacione (10×)

| min_depth | min_af | Precision | Recall | F1 |
|---|---|---|---|---|
| 0 | 0.0 | 91.0% | 96.1% | 93.5% |
| 3 | 0.5 | 98.7% | 90.6% | 94.5% |
| **5** | **0.6** | 100.0% | 81.4% | 89.7% |
| 8 | 0.6 | 100.0% | 65.5% | 79.1% |
| 5 | 0.8 | 100.0% | 81.1% | 89.6% |
| 10 | 0.8 | 100.0% | 50.7% | 67.3% |
