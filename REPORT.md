# Rindërtimi i gjenomit të ADN-së nga lexime me zhurmë
### Raporti përfundimtar — Dizajni dhe Analiza e Algoritmeve

## 1. Problemi
Një sekuencer nuk e lexon gjenomin e plotë. Ai prodhon miliona **lexime** të shkurtra (~150 baza), të marra nga pozicione të rastësishme, nga të dyja fijet e ADN-së dhe me **gabime**: zëvendësime, insertime dhe fshirje (~1.2%). Detyra është:

1. të gjenden leximet që mbivendosen, pa krahasuar çdo çift (O(n²));
2. të llogaritet mbivendosja **e përafërt**, sepse gabimet e pengojnë krahasimin e saktë;
3. të ndërtohet grafi i mbivendosjeve dhe të rindërtohet gjenomi (contig-ët);
4. të korrigjohen gabimet e sekuencimit me konsensus;
5. të gjenden **mutacionet** e mostrës kundrejt një gjenomi referencë, duke i dalluar nga zhurma;
6. të maten saktësia, koha, memoria dhe shkallëzimi nga mijëra deri në qindra mijëra lexime.

**Qëllimi i projektit:** asnjë algoritëm i vetëm nuk e zgjidh problemin. Zgjidhja është një **kombinim algoritmesh**, ku secili heq pengesën e radhës: indeksimi heq O(n²), DP me brez ul koston e rreshtimit, grafi heq redundancën, rregulli i përsëritjeve heq bashkimet e gabuara, konsensusi heq gabimet dhe seed-chain-extend gjen mutacionet. Projekti u ndërtua **fazë pas faze**, dhe pas çdo faze u mat sa fitohet.

**Të dhënat:** për të matur saktësinë duhet të dihet e vërteta. Prandaj simulatori (`dna/simulate.py`) krijon:
- një gjenom referencë me përsëritje;
- gjenomin e mostrës (referenca + SNP-të dhe indel-et 1–5 bp);
- lexime me gabime, cilësi phred, fije të kundërt, dublikata dhe mbulim të pabarabartë.

## 2. Arkitektura

```
reads.fastq
   │  Faza 3  minimizers (k=15, w=5) → indeks i renditur → votim diagonal → kandidatë
   │  Faza 4  DP me brez rreth diagonales → mbivendosje (gjatësia, identiteti, tipi)
   │  Faza 5  graf i orientuar → hiq të përmbajturat → kufiri i shkallës → reduktim tranzitiv → tips
   │  Faza 6  mbulim lakmitar me rrugë me peshë maksimale + rregulli i dominancës te degëzimet
   │  Faza 7  hartëzo leximet te contig-ët → votim me peshë phred → konsensus (2 raunde)
   │  Faza 8  seed-chain-extend kundrejt referencës → normalizim → filtër → variants.vcf
   ▼  Faza 9  vlerësim (identiteti, mbulimi, N50 i korrigjuar, precision/recall) → report.md
contigs.fasta, variants.vcf, stats.json, report.md
```

| Moduli | Përmbajtja |
|---|---|
| `seqio.py` | FASTA/FASTQ, kodimi 2-bit në `uint8`, reverse complement |
| `simulate.py` | gjenerimi i të dhënave dhe i së vërtetës |
| `naive.py` | zgjidhja bazë O(n²) (Faza 2) |
| `minimizer.py`, `index.py` | minimizers, indeksi, kandidatët (Faza 3) |
| `align.py` | DP i plotë, DP me brez, semi-global me traceback, NW (Fazat 2, 4, 7, 8) |
| `overlap.py`, `graph.py` | klasifikimi i mbivendosjeve, grafi dhe layout-i (Fazat 2, 5, 6) |
| `consensus.py` | hartëzimi, pileup-i dhe konsensusi (Faza 7) |
| `variants.py` | thirrja e mutacioneve, VCF (Faza 8) |
| `evaluate.py`, `report.py` | metrikat dhe raporti (Fazat 2, 6, 9) |

Kernelët e rëndë (DP, minimizers, hartëzimi) kompilohen me **Numba** në kod makine. Pa të, Python do të ishte ~100 herë më i ngadaltë.

## 3. Algoritmet dhe kompleksiteti
n = numri i leximeve, L = gjatësia e leximit (~150), G = gjatësia e gjenomit, c = mbulimi (n·L/G), b = gjysmë-gjerësia e brezit.

| Hapi | Algoritmi | Koha | Memoria | Pse ky algoritëm |
|---|---|---|---|---|
| Zgjidhja bazë | DP i plotë për çdo çift | O(n² L²) | O(L) | e saktë, por 215 orë për 100K lexime |
| Indeksimi | (w,k)-minimizers + varg i renditur + kërkim binar | O(n L log(nL)) | O(nL/w) | vetëm çiftet që ndajnë minimizers bëhen kandidatë |
| Kandidatët | votim diagonal + kuota sipas klasës (djathtas / majtas / brenda) | O(n · hits) | O(n · max_cand) | ~c·const kandidatë për lexim në vend të n |
| Maskimi i përsëritjeve | minimizer me > max(10, 4·mediana) ndodhi injorohet | O(1) për minimizer | – | përsëritjet krijojnë "yje" kandidatësh |
| Mbivendosja | DP me brez rreth diagonales | O(L·b), b = 8 + 0.08L | O(L) | mbivendosja e vërtetë ndodhet afër diagonales |
| Grafi | nyje të orientuara (2r, 2r+1) + brinjë komplementare | O(E) | O(E) | trajton njëkohësisht të dyja fijet |
| Thjeshtimi | të përmbajturat, kufiri i shkallës, reduktim tranzitiv (Myers 2005), tips | O(E·d) | O(E) | heq brinjët redundante dhe degët qorre |
| Layout-i | max-weight path cover lakmitar + union-find + dominanca | O(E log E) | O(V) | rrugë me peshë maksimale, ndalet te përsëritjet e paqarta |
| Hartëzimi | indeks minimizers i contig-ëve + semi-global me brez + traceback | O(n · L · b) | O(G + L·b) | linear në n |
| Konsensusi | votim i peshuar 1 − 10^(−Q/10) + insertime | O(n L + G) | O(5G) | gabimet e pavarura humbin votimin |
| Mutacionet | k-mer unikë → zinxhir LIS → NW mes ankorave | O(m log m + Σ gap²) | O(G) | DP i plotë O(contig·G) është i pamundur |
| Vlerësimi | Myers bit-vector O(G·contig/64) ose ankora (Faza 9) | ~linear | O(G) | ankorat japin të njëjtin rezultat ~90× më shpejt |

**Kompleksiteti total:** O(n·L·(b + log n) + G log G), pra pothuajse linear në n. Naive është O(n²·L²).

## 4. Rezultatet kryesore
Të gjitha matjet janë bërë mbi të dhëna të simuluara, ku e vërteta dihet: lexime 150 bp, 1.2% gabime, mbulim 30×, në një MacBook. Tabelat e plota janë te `results/` dhe te seksionet e fazave në [README.md](README.md).

### 4.1 Pipeline-i i plotë

| Metrika | 20K lexime (gjenom 100 kb) | 100K lexime (gjenom 500 kb) |
|---|---|---|
| Koha totale / memoria | **11.2 s** / 321 MB | **62.9 s** / 838 MB |
| Krahasime / naive n(n−1) | 506 K / 400 M (0.13%) | 2.5 M / 10 G (0.025%) |
| Mbivendosje / identiteti mesatar | 480 K / 97.78% | 2.4 M / 97.78% |
| Lexime të përfshira në contig-ë | 99.91% | 99.96% |
| Contig-ë / N50 / më i gjati | 18 / 13.2 kb / 24.6 kb | 95 / 22.2 kb / 75.3 kb |
| Bashkime të gabuara | **0** | **0** |
| Gjenomi i mbuluar | 99.84% | 99.88% |
| Distanca e editimit / identiteti | 15 / **99.985%** | 192 / **99.962%** |
| Mutacione: precision / recall / F1 | **100%** / 98.3% / **99.1%** | **100%** / 97.6% / **98.8%** |

### 4.2 Shkallëzueshmëria

![Shkallëzueshmëria](results/faza10_scalability.png)

| Lexime | 1K | 5K | 20K | 50K | 100K |
|---|---|---|---|---|---|
| Pipeline-i (matur) | 0.7 s | 2.8 s | 11.3 s | 30.7 s | **65 s** |
| Naive O(n²) (ekstrapoluar nga Faza 2) | 78 s | 32 min | 8.6 orë | 54 orë | **215 orë** |

Pjerrësia log-log e kohës është **1.05**, pra koha rritet linearisht. Memoria rritet linearisht (~7 KB për lexim).

### 4.3 Ablation: pse duhet kombinimi (100K lexime)

| Hapi | Koha | N50 i korr. | Bashkime të gabuara | Identiteti | F1 mutacionet |
|---|---|---|---|---|---|
| Naive O(n²) | ~215 orë | – | – | – | – |
| + indeksi me minimizers | 211 s | 26.4 kb | 2 | 98.72% | 90.8% |
| + DP me brez | **58 s** | 26.4 kb | 2 | 98.72% | 90.8% |
| + grafi i thjeshtuar | 57 s | **34.5 kb** | 2 | 98.72% | 91.8% |
| + rregulli i përsëritjeve | 56 s | 22.2 kb | **0** | 98.72% | 94.1% |
| + konsensusi | 63 s | 22.2 kb | 0 | **99.96%** | **98.8%** |

Çdo algoritëm zgjidh një problem tjetër: **indeksi** ulet nga 215 orë në 3.5 minuta; **brezi** e ul kohën edhe 3.6 herë; **grafi** rrit vazhdimësinë; **rregulli i përsëritjeve** heq bashkimet e gabuara; **konsensusi** heq gabimet e sekuencimit dhe me to mutacionet e rreme.

### 4.4 Ndjeshmëria ndaj të dhënave

![Mbulimi dhe gabimet](results/faza10_sensitivity.png)

- **Mbulimi:** F1 e mutacioneve është 60% te 5×, 87.5% te 10×, 95.8% te 20× dhe 98–99.6% nga 30× e lart.
- **Gabimet:** me pragun adaptiv, F1 mbetet 98.8% deri në 3% gabime, kurse te 5% është 93.5%.

### 4.5 Mutacionet

| Të dhënat | Mutacione të vërteta | Precision | Recall | F1 |
|---|---|---|---|---|
| 100K lexime (30×) | 624 | **100%** | 97.6% | **98.8%** |
| 200 kb, 1,106 mutacione (30×) | 1,106 | **100%** | 97.6% | **98.8%** |
| e njëjta pa konsensus | 1,106 | 97.4% | 94.8% | 96.1% |
| e njëjta pa filtër | 1,106 | 97.4% | 99.6% | 98.5% |

Mutacionet e humbura janë pothuajse të gjitha **thirrur, por janë filtruar** (thellësia < 5 në zona me mbulim të ulët). Me `--min-depth 3 --min-af 0.5` F1 arrin 99.5%, me precision 99.9%.

## 5. Problemet e gjetura gjatë zhvillimit
Matja pas çdo faze zbuloi gabime që nuk dukeshin nga kodi:

| Faza | Problemi | Si u zbulua | Zgjidhja |
|---|---|---|---|
| 2 | simulatori nuk krijonte lexime në fund të gjenomit | testi i mbulimit | kufiri i saktë i pozicioneve |
| 5 | 12 kandidatë për lexim këpusnin grafin | analiza e ndërprerjeve te contig-ët | kuota 24 për klasë |
| 6 | greedy ndërtonte contig-ë kimerikë te përsëritjet | metrika e re e bashkimeve të gabuara | rregulli i dominancës (0.3) |
| 7 | contig-ët rritnin "bisht" të rremë në çdo raund | identiteti binte në raundin e 2-të | pa insertime në 20 bazat e skajeve |
| 8 | filtri kontrollonte bazën më të votuar, jo bazën e contig-ut | testi me gabim të futur në draft | mbështetja matet për bazën e contig-ut |
| 8 | mutacion i rremë nga një contig brenda përsëritjes, i vendosur te kopja e gabuar | prova përfundimtare mbi `data/` | filtër: ≥ 80% e ankorave duhet të pajtohen me vendosjen |
| 10 | fragmentim me gabime ≥ 2% | eksperimenti i shkallës së gabimeve | max_error i vlerësuar nga të dhënat |
| 10 | fragmentim me mbulim 50× | eksperimenti i mbulimit | kuota e kandidatëve sipas mbulimit |

## 6. Kufizimet
1. **Përsëritjet më të gjata se leximet.** Kur një përsëritje (p.sh. 500 bp) është më e gjatë se leximi (150 bp) dhe kopjet ndryshojnë ≤ 1%, asnjë lexim nuk e kalon të tërën. Atëherë rruga e saktë nuk mund të dallohet: te një gjenom me 30 kopje mbeten 10–12 bashkime të gabuara (Faza 6). Ky është kufi teorik i leximeve të shkurtra.
2. **Mbulimi i ulët (< 10×):** gjenomi ka boshllëqe dhe votimi nuk është i besueshëm.
3. **Gabime ≥ 5%:** shumë pak k-mer-a mbijetojnë pa gabim, dhe gjetja e kandidatëve bëhet pengesa.
4. **Rindërtimi lakmitar** nuk garanton zgjidhjen optimale: problemi i rrugës më të mirë në graf është NP i vështirë, dhe heuristika e zgjedh brinjën më të mirë lokalisht.
5. **Mutacionet krahasohen me një referencë** dhe vetëm për SNP-të dhe indel-et e vogla (1–5 bp). Ndryshimet strukturore (inversione, dyfishime të mëdha) nuk zbulohen.
6. **Të dhënat janë të simuluara.** Gabimet e leximeve reale (p.sh. homopolimere te Nanopore, cilësi që bie në fund të leximit te Illumina) kanë strukturë tjetër.

## 7. Përmirësime të mundshme
- **Lexime të çiftuara (paired-end) ose lexime të gjata:** zgjidhin përsëritjet që leximet e shkurtra nuk i kalojnë.
- **Analiza e mbulimit:** një contig me mbulim 2× më të lartë se mesatarja është me shumë gjasë një përsëritje e palosur.
- **Spaced seeds ose k adaptiv:** për lexime me shumë gabime.
- **Graf de Bruijn** si alternativë për lexime të shkurtra dhe me pak gabime, si dhe layout që optimizon rrugët globalisht, jo lakmitarisht.
- **Paralelizimi:** rreshtimi i kandidatëve dhe hartëzimi janë të pavarur për çdo lexim. Me `numba.prange` koha do të ndahej sipas numrit të bërthamave.

## 8. Ekzekutimi
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m dna simulate -o data --genome-length 100000 --coverage 30
.venv/bin/python -m dna assemble --reads data/reads.fastq -o out \
    --truth-genome data/sample.fasta --reference data/reference.fasta \
    --truth-mutations data/truth_mutations.tsv
# -> out/contigs.fasta, out/variants.vcf, out/report.md, out/stats.json
for t in 1 2 3 4 5 6 7 8 9 10; do .venv/bin/python tests/test_faza$t.py; done
```
Me të dhëna reale mjafton `--reads` (FASTQ). Opsioni `--reference` shton thirrjen e mutacioneve, dhe opsionet e tjera `--truth-*` përdoren vetëm për vlerësim. Eksperimentet e çdo faze riprodhohen me `python -c "from dna.experiments import fazaN; fazaN()"`.

## 9. Përfundimi
Rindërtimi i gjenomit nga lexime me zhurmë nuk zgjidhet me një algoritëm të vetëm. Projekti tregon, me matje pas çdo hapi, se **kombinimi** i indeksimit me minimizers, rreshtimit me brez, grafit të thjeshtuar, rregullit të përsëritjeve, konsensusit të peshuar dhe seed-chain-extend e kthen problemin:
- nga **215 orë në 65 sekonda** për 100,000 lexime, me kohë që rritet linearisht;
- në contig-ë **pa asnjë bashkim të gabuar**, me **identitet 99.96%**;
- në thirrje mutacionesh me **precision 100% dhe F1 98.8%**.

Kufijtë që mbeten (përsëritjet më të gjata se leximet, mbulimi < 10×, gabimet ≥ 5%) janë të matur dhe të shpjeguar, dhe për secilin ka një drejtim të qartë përmirësimi.
