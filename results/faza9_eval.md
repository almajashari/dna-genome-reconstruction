### A. Identiteti me ankora (Faza 9) vs. kërkimi i saktë Myers (Faza 2)

| Të dhënat | Contig-ë | Distanca e editimit (Myers) | Distanca e editimit (ankora) | Koha Myers (s) | Koha me ankora (s) |
|---|---|---|---|---|---|
| 5K lexime | 13 | 10 | 10 | 0.72 | 0.07 |
| 20K lexime | 18 | 15 | 15 | 8.63 | 0.05 |

### B. Të gjitha statistikat e kërkuara

| Statistika | 20K lexime | 100K lexime |
|---|---|---|
| Lexime | 20,000 | 100,000 |
| Gjatësia mesatare / cilësia mesatare phred | 149.4 bp / Q34.1 | 149.5 bp / Q34.1 |
| Krahasime (kandidatë) / naive n(n−1) | 506,337 / 399,980,000 (0.127%) | 2,524,592 / 9,999,900,000 (0.025%) |
| Mbivendosje / identiteti mesatar | 480,336 / 97.78% | 2,401,445 / 97.78% |
| Lexime në layout / të përfshira në contig-ë | 19.9% / 99.91% | 20.0% / 99.96% |
| Contig-ë / N50 / më i gjati | 18 / 13,207 / 24,612 | 95 / 22,180 / 75,334 |
| N50 i korrigjuar / bashkime të gabuara | 13,207 / 0 | 22,180 / 0 |
| Pjesa e gjenomit e mbuluar / dyfishimi | 99.84% / 1.013 | 99.88% / 1.016 |
| Distanca e editimit / identiteti | 15 / 99.985% | 192 / 99.962% |
| Mutacione: TP / të vërteta | 115 / 117 | 609 / 624 |
| Mutacione: precision / recall / F1 | 100.0% / 98.3% / 99.1% | 100.0% / 97.6% / 98.8% |
| Koha totale / memoria maksimale | 11.2 s / 321 MB | 62.9 s / 838 MB |

Koha sipas fazave (100K lexime):

| Faza | Sekonda | % |
|---|---|---|
| load reads | 0.09 | 0.1% |
| minimizer index | 0.91 | 1.5% |
| candidate generation | 10.58 | 16.8% |
| overlap alignment | 40.67 | 64.7% |
| overlap graph | 0.34 | 0.5% |
| layout (greedy) | 0.08 | 0.1% |
| consensus polishing | 6.40 | 10.2% |
| variant calling | 3.31 | 5.3% |
| evaluation | 0.32 | 0.5% |
