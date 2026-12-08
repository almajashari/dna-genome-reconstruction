# Plani i projektit — Rindërtimi i ADN-së nga lexime me zhurmë

**Qëllimi:** të kombinohen algoritme për string-e, grafe dhe optimizim, në mënyrë që rindërtimi i gjenomit të jetë sa më i saktë, sa më i shpejtë dhe me sa më pak memorie. Kontributi i secilit algoritëm tregohet me matje.

**Parimi i punës:** fillojmë me zgjidhjen më të thjeshtë (naive), e cila shërben si bazë krahasimi. Pastaj shtojmë një algoritëm në çdo fazë dhe masim sa e përmirëson rezultatin. Çdo fazë mbyllet me kod që punon, një test, dhe një rresht të ri në tabelën e krahasimit.

---

## Faza 0 — Kuptimi i problemit dhe struktura
- Përcaktimi i hyrjes (FASTQ/FASTA, cilësia phred, parametrat k, min_overlap, error_rate) dhe i daljes (sekuenca, mutacionet, statistikat).
- Struktura e projektit, mjedisi Python (numpy, numba).
- **Dalja:** folderi i projektit, README, `requirements.txt`.

## Faza 1 — Të dhënat: gjeneruesi dhe I/O
- Gjenom i rastësishëm me zona të përsëritura → mutacione (SNP, INS, DEL) → lexime me gabime, reverse-complement, duplikata dhe mbulim të pabarabartë.
- Leximi dhe shkrimi i FASTA/FASTQ, kodimi A/C/G/T → 0..3.
- **Pse:** pa një gjenom të njohur nuk mund të matet saktësia.
- **Testi:** leximet riprodhojnë gjenomin kur hiqen gabimet.

## Faza 2 — Zgjidhja bazë (naive)
- Krahasohet çdo lexim me çdo lexim → **O(n²·L²)**.
- Mbivendosjet gjenden me DP të plotë, pastaj bashkim i thjeshtë lakmitar.
- **Pse:** kjo është pika e referencës, dhe çdo fazë tjetër krahasohet me të.
- **Matja:** koha, numri i krahasimeve, saktësia (vetëm për dataset-e të vogla, deri në ~2K lexime).

## Faza 3 — Indeksimi dhe gjenerimi i kandidatëve (string processing)
- k-mer hashing → (w,k)-minimizers → indeks i invertuar (vargje të renditura + binary search).
- Maskimi i k-mer-ave shumë të shpeshtë (përsëritjet), votimi sipas diagonales, kuotat për kandidatët.
- **Kompleksiteti:** O(N log N) për ndërtimin, O(n·c) kandidatë në vend të O(n²).
- **Matja:** krahasimet, krahasuar me naive-n; mbivendosjet e humbura (recall).

## Faza 4 — Mbivendosja e përafërt (programim dinamik)
- Alignment "overlap" me brez (banded DP) rreth diagonales nga Faza 3: **O(L·b)** në vend të O(L²).
- Klasifikimi: dovetail / përmbajtje, me tolerancë; filtrimi sipas gjatësisë dhe identitetit.
- **Testi:** krahasim me DP-në e plotë në raste të rastësishme.

## Faza 5 — Grafi i mbivendosjeve (grafe)
- Dy nyje për lexim (forward / reverse-complement), brinjë me peshë = gjatësia × identiteti.
- Thjeshtimi: heqja e leximeve të përmbajtura → kufizimi i shkallës → reduktimi tranzitiv (Myers) → heqja e "tips".
- **Matja:** brinjët para dhe pas, nyjet me degëzim.

## Faza 6 — Rindërtimi i gjenomit (optimizim)
- Mbulim lakmitar me rrugë me peshë maksimale + union-find (pa cikle, pa bashkim me komplementin).
- Trajtimi i përsëritjeve: te degëzimet e paqarta contig-u ndërpritet, në vend që të rrezikohet një bashkim kimerik.
- **Kompleksiteti:** O(E log E).
- **Matja:** contigs, N50, contigs kimerikë.

## Faza 7 — Korrigjimi i gabimeve (konsensus)
- Hartëzimi i të gjitha leximeve te contig-ët (minimizers + banded DP me traceback).
- Votim i peshuar me cilësinë phred për çdo pozicion, insertimet, delecionet; disa iterime.
- **Matja:** identiteti i contig-ëve para dhe pas konsensusit.

## Faza 8 — Detektimi i mutacioneve
- Seed-chain-extend: k-mer unikë → zinxhiri LIS O(m log m) → DP mes ankorave.
- Normalizimi i indel-eve, filtrimi PASS/LowQual (thellësia, frekuenca), dallimi zhurmë vs. mutacion.
- Pozicionet me alel dytësor të fortë.
- **Matja:** precision, recall, F1 kundrejt mutacioneve të vërteta.

## Faza 9 — Vlerësimi dhe statistikat
- Distanca e editimit (Myers bit-vector, ose alignment global me ankora), saktësia, mbulimi i gjenomit.
- Leximet e përdorura, mbivendosjet, cilësia mesatare, gjatësia, koha për fazë, memoria maksimale.

## Faza 10 — Eksperimentet: shkallëzueshmëria dhe ablation
- **Shkallëzueshmëria:** 1K → 5K → 20K → 50K → 100K lexime (koha, memoria, krahasimet, saktësia).
- **Ablation:** versioni naive → +indeksi → +grafi i thjeshtuar → +trajtimi i përsëritjeve → +konsensusi; tabela tregon sa kontribuon secili algoritëm.
- **Parametrat:** ndikimi i k, min_overlap, max_error.

## Faza 11 — Raporti dhe prezantimi
- Përshkrimi i problemit, algoritmet, kompleksiteti, rezultatet (tabela + grafikë), kufizimet (përsëritjet, mbulimi i ulët) dhe përmirësimet e mundshme.

---

| Faza | Kërkesa e detyrës që mbulon |
|---|---|
| 3 | 1, 2, sfida a |
| 4 | 1, 5 |
| 5 | 3, sfida c |
| 6 | 4, sfidat e, f |
| 7 | 5, sfida b |
| 8 | 6, sfida b |
| 9 | Dalja c, Metrikat |
| 10 | 7, sfidat d, g |
