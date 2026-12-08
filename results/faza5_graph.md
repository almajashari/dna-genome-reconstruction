### A. Hapat e thjeshtimit (20,000 lexime)

| Varianti | Nyje | Brinjë | Nyje me degëzim | Brinjë të rreme | Contigs | N50 | Contigs të gabuar | Identiteti | Koha e grafit |
|---|---|---|---|---|---|---|---|---|---|
| pa graf (greedy si në Fazën 2) | 40,000 | 17,786 | – | – | 11 | 24,449 | 0 | 96.13% | 0.018 s |
| + heqja e të përmbajturve | 7,966 | 17,786 | 7942 | 31 | 11 | 24,449 | 0 | 96.13% | 0.006 s |
| + kufiri i shkallës (8) | 7,966 | 17,776 | 7942 | 25 | 11 | 24,449 | 0 | 96.13% | 0.014 s |
| + reduktimi tranzitiv | 7,966 | 3,984 | 22 | 10 | 11 | 24,449 | 0 | 96.13% | 0.043 s |
| + heqja e tips (grafi i plotë) | 7,966 | 3,984 | 22 | 10 | 11 | 24,449 | 0 | 96.13% | 0.047 s |

### B. Kandidatët për klasë (Faza 3) dhe vazhdimësia (20,000 lexime)

| Kandidatë/klasë | Krahasime | Alignment | Contigs | N50 | Më i gjati | Identiteti |
|---|---|---|---|---|---|---|
| 12 | 332,078 | 6.0 s | 52 | 4,318 | 10,744 | 98.49% |
| 16 | 400,100 | 6.9 s | 25 | 10,360 | 18,276 | 98.73% |
| 20 | 458,872 | 7.6 s | 18 | 10,605 | 18,559 | 98.75% |
| 24 | 506,337 | 8.1 s | 11 | 24,449 | 30,230 | 96.13% |
| 32 | 565,793 | 8.7 s | 11 | 17,353 | 24,713 | 98.78% |
| 48 | 591,597 | 8.8 s | 10 | 24,449 | 26,085 | 98.12% |

### C. Shkallëzueshmëria e grafit

| Lexime | Të përmbajtur | Nyje | Brinjë (fillim → fund) | Nyje me degëzim | Brinjë të rreme | Koha e grafit | Koha totale | Contigs | N50 | Memoria |
|---|---|---|---|---|---|---|---|---|---|---|
| 5,000 | 3,999 | 2,002 | 4,548 → 1,008 | 22 | 13 | 0.01 s | 2.5 s | 6 | 15,357 | 159 MB |
| 20,000 | 16,017 | 7,966 | 17,786 → 3,984 | 22 | 10 | 0.05 s | 9.6 s | 11 | 24,449 | 294 MB |
| 50,000 | 39,930 | 20,140 | 45,432 → 10,054 | 40 | 8 | 0.15 s | 25.0 s | 34 | 32,248 | 461 MB |
| 100,000 | 79,999 | 40,002 | 89,166 → 19,978 | 82 | 11 | 0.34 s | 55.7 s | 63 | 36,693 | 735 MB |
