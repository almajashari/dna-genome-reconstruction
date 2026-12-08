# Rindërtimi i ADN-së nga lexime me zhurmë

Projekt për lëndën **Dizajni dhe Analiza e Algoritmeve**.

Sekuencuesit e ADN-së nuk e lexojnë gjenomin të tërin. E japin në mijëra copa të shkurtra (lexime, ~150 baza), me gabime dhe në renditje të rastësishme. Në këtë projekt kam ndërtuar një program që nga këto copa:

1. **rindërton gjenomin**, duke i bashkuar copat në sekuenca të gjata (*contig*-e);
2. **korrigjon gabimet** e sekuencimit;
3. **gjen mutacionet** krahasuar me një gjenom referencë.

Projekti është ndërtuar fazë pas faze sipas [PLAN.md](PLAN.md). Shpjegimi i plotë i algoritmeve, kompleksitetit dhe rezultateve është te **[REPORT.md](REPORT.md)**.

**Rezultati kryesor:** 100,000 lexime rindërtohen në një gjenom prej 500 kb për rreth **1 minutë**. Metoda naive do të zgjaste ~215 orë. Saktësia është **99.96%**, me **0 bashkime të gabuara**, dhe mutacionet gjenden me **precision 100%**.

## Instalimi

Duhet Python 3.10 ose më i ri.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Libraritë që përdoren:
- `numpy`;
- `numba`, që e bën kodin shumë më të shpejtë;
- `psutil`, për matjen e memories;
- `matplotlib`, për grafikët.

## Ekzekutimi

Mënyra më e thjeshtë:

```bash
bash run.sh          # krijon të dhënat (nëse mungojnë), rindërton gjenomin, gjen mutacionet
bash run.sh test     # njësoj, plus të gjitha testet
```

Ose hap pas hapi:

```bash
# 1. krijo të dhëna testuese (gjenom 20 kb, mbulim 30x)
.venv/bin/python -m dna simulate -o data --genome-length 20000 --coverage 30

# 2. statistikat e leximeve
.venv/bin/python -m dna stats --reads data/reads.fastq

# 3. rindërtimi + korrigjimi + mutacionet + vlerësimi
.venv/bin/python -m dna assemble --reads data/reads.fastq -o out \
    --truth-genome data/sample.fasta \
    --reference data/reference.fasta \
    --truth-mutations data/truth_mutations.tsv
```

Rezultatet ruhen te dosja `out/`:

| Skedari | Përmbajtja |
|---|---|
| `report.md` | raporti i lexueshëm me të gjitha statistikat |
| `contigs.fasta` | gjenomi i rindërtuar |
| `variants.vcf` | mutacionet e gjetura (PASS = të besueshme, LowQual = të refuzuara) |
| `ambiguous_sites.tsv` | pozicionet ku leximet nuk pajtohen mes vete |
| `stats.json` | të gjithë numrat në format JSON |

Shembull me të dhënat 20 kb:
- 14 contig-e;
- saktësi 99.94%;
- 26 nga 28 mutacione të gjetura, asnjë i gabuar;
- rreth 2.5 sekonda.

## Struktura

```
dna/          kodi burimor
tests/        testet (test_faza1.py ... test_faza10.py, 41 teste)
results/      tabelat dhe grafikët e eksperimenteve
run.sh        ekzekuton gjithë projektin me një komandë
PLAN.md       plani i fazave
REPORT.md     raporti përfundimtar
```

## Fazat dhe algoritmet

| Faza | Çka bën | Skedari | Algoritmi / ideja |
|---|---|---|---|
| 0 | Plani dhe struktura | `PLAN.md` | – |
| 1 | Gjenerimi i të dhënave dhe leximi i skedarëve | `seqio.py`, `simulate.py` | gjenom i rastësishëm me përsëritje, mutacione dhe lexime me gabime |
| 2 | Zgjidhja bazë (naive) | `naive.py`, `align.py`, `evaluate.py` | krahasim i të gjitha çifteve O(n²), DP O(L²), algoritmi i Myers |
| 3 | Indeksi | `minimizer.py`, `index.py` | minimizers (k=15, w=5) + indeks i invertuar; krahasohen vetëm çiftet kandidate, O(n) |
| 4 | Rreshtimi me brez | `align.py` | banded DP, O(L·b) në vend të O(L²) |
| 5 | Grafi i mbivendosjeve | `graph.py` | heqja e leximeve të përmbajtura, reduktimi tranzitiv, heqja e "tips" |
| 6 | Rindërtimi dhe përsëritjet | `graph.py` | rrugë lakmitare me rregull dominance te degëzimet, që shmang bashkimet e gabuara |
| 7 | Korrigjimi i gabimeve | `consensus.py` | hartëzimi i leximeve + votim me peshë sipas cilësisë phred |
| 8 | Mutacionet | `variants.py` | seed-chain-extend: k-mer unikë, LIS, rreshtim mes ankorave, filtër PASS/LowQual |
| 9 | Vlerësimi | `report.py` | saktësia, mbulimi i gjenomit, N50, precision/recall |
| 10 | Eksperimentet | `experiments.py` | shkallëzueshmëria, ablation, parametrat adaptivë |
| 11 | Raporti | `REPORT.md` | – |

## Rezultatet kryesore

**Shpejtësia (100,000 lexime):**

| Versioni | Koha |
|---|---|
| Naive, Faza 2 (parashikim) | ~215 orë |
| + indeksi, Faza 3 | 131 s |
| + rreshtimi me brez, Faza 4 | 42 s |
| Gjithë pipeline-i (me korrigjim dhe mutacione) | ~63 s |

Koha rritet **linearisht** me numrin e leximeve.

**Saktësia e contig-ëve (20,000 lexime):**

| Matja | Para korrigjimit | Pas korrigjimit (Faza 7) |
|---|---|---|
| Saktësia | 98.75% | **99.985%** |
| Gabime për 10 kb | 125 | **1.5** |

**Mutacionet:**

| Të dhënat | Precision | Recall | F1 |
|---|---|---|---|
| 20K lexime (30×) | 100% | 98.3% | 99.1% |
| 100K lexime (30×) | 100% | 97.6% | 98.8% |
| 10× mbulim | 100% | 81.4% | 89.7% |

Tabelat e plota për secilën fazë janë te dosja `results/`. Grafikët dhe analiza janë te [REPORT.md](REPORT.md).

## Testet

```bash
for f in tests/test_faza*.py; do .venv/bin/python $f; done
```

Për secilën fazë ka teste që kontrollojnë, për shembull, që:
- pa gabime, gjenomi rindërtohet saktësisht;
- metoda me indeks jep të njëjtin rezultat si ajo naive;
- rreshtimi me brez jep të njëjtin rezultat si DP-ja e plotë;
- korrigjimi heq gabimet pa i "korrigjuar" mutacionet e vërteta;
- gabimet e sekuencimit nuk dalin si mutacione të rreme.

Gjithsej janë 41 teste, dhe të gjitha kalojnë.

## Kufizimet

- Përsëritjet **më të gjata se leximet** nuk mund të zgjidhen plotësisht me lexime të shkurtra. Në këto zona contig-ët ndërpriten.
- Te mbulimi i ulët (10×) disa mutacione humbin, sepse filtri kërkon të paktën 5 lexime.
- Të dhënat janë të simuluara. Për të dhëna reale do të duheshin, për shembull, lexime të çiftuara (paired-end).
