"""Experiments of each phase (tables written to results/)."""
import json
import os
import subprocess
import sys
import time

import numpy as np

from .evaluate import true_overlap_keys, pair_recall
from .index import MinimizerIndex, candidate_pairs
from .seqio import read_reads
from .simulate import simulate


def _assemble(reads, out, *extra):
    subprocess.run([sys.executable, "-m", "dna", "assemble", "--quiet", "--reads", reads,
                    "-o", out, *extra], check=True)
    with open(os.path.join(out, "stats.json")) as fh:
        return json.load(fh)


def faza3(bench_naive="bench_naive", out="bench_index", sizes=(5000, 20000, 50000, 100000)):
    """Faza 3 results were produced with full DP on the candidates."""
    os.makedirs(out, exist_ok=True)
    md = []

    # ---- A. indexed vs naive on the same data --------------------------------
    md += ["### A. Me indeks vs. naive (të njëjtat të dhëna)", "",
           "| Lexime | Krahasime naive | Krahasime me indeks | % e naive | Koha naive | "
           "Koha me indeks | Përshpejtimi | Contigs (naive / indeks) | N50 (naive / indeks) | "
           "Identiteti (naive / indeks) |", "|" + "---|" * 10]
    naive_fit = []
    for d in sorted(os.listdir(bench_naive), key=lambda x: int(x[1:]) if x[1:].isdigit() else 0):
        if not d.startswith("n"):
            continue
        base = os.path.join(bench_naive, d)
        with open(os.path.join(base, "out", "stats.json")) as fh:
            nv = json.load(fh)
        ix = _assemble(os.path.join(base, "data", "reads.fastq"), os.path.join(out, d),
                       "--align", "full", "--truth-genome", os.path.join(base, "data", "sample.fasta"))
        tn, ti = nv["time_seconds"]["total"], ix["time_seconds"]["total"]
        naive_fit.append((nv["reads"], nv["time_seconds"]["all-pairs overlap alignment"]))
        md.append(f"| {nv['reads']:,} | {nv['comparisons']:,} | {ix['comparisons']:,} | "
                  f"{100 * ix['comparisons'] / nv['comparisons']:.2f}% | {tn:.1f} s | {ti:.1f} s | "
                  f"{tn / ti:.0f}× | {nv['contigs']} / {ix['contigs']} | {nv['n50']:,} / "
                  f"{ix['n50']:,} | {100 * nv['contig_identity']:.2f}% / "
                  f"{100 * ix['contig_identity']:.2f}% |")
    n_arr = np.array([r[0] for r in naive_fit], float)
    t_arr = np.array([r[1] for r in naive_fit])
    c_naive = float((t_arr * n_arr ** 2).sum() / (n_arr ** 4).sum())

    # ---- B. parameters k and w -----------------------------------------------
    reads = read_reads(os.path.join(bench_naive, "n1600", "data", "reads.fastq"))
    truth = true_overlap_keys(reads, 50)
    n = len(reads)
    md += ["", "### B. Ndikimi i k dhe w (1,600 lexime, pa kufi kandidatësh)", "",
           "| k | w | Minimizers | Indeksi (KB) | Kandidatë | % e naive | Recall i çifteve të vërteta |"
           " Koha (s) |", "|" + "---|" * 8]
    for k, w in [(11, 5), (13, 5), (15, 5), (17, 5), (21, 5), (25, 5),
                 (15, 1), (15, 3), (15, 10), (15, 20)]:
        t0 = time.perf_counter()
        idx = MinimizerIndex(reads, k, w)
        A, B, *_ = candidate_pairs(reads, idx, max_cand=10 ** 6)
        dt = time.perf_counter() - t0
        md.append(f"| {k} | {w} | {idx.n_total:,} | {idx.nbytes() / 1024:.0f} | {len(A):,} | "
                  f"{100 * len(A) / (n * (n - 1)):.2f}% | {100 * pair_recall(truth, A, B, n):.1f}% | "
                  f"{dt:.2f} |")

    # ---- C. scalability ----------------------------------------------------------
    md += ["", "### C. Shkallëzueshmëria", "",
           "| Lexime | Krahasime naive | Kandidatë | % e naive | Kandidatë / lexim | Recall | "
           "Indeksi | Kandidatët | DP mbi kandidatët | Totali | Naive (parashikim) | Memoria |",
           "|" + "---|" * 12]
    for n in sizes:
        d = os.path.join(out, f"scale_n{n}")
        simulate(os.path.join(d, "data"), genome_length=int(n * 150 / 30), n_reads=n, seed=7)
        st = _assemble(os.path.join(d, "data", "reads.fastq"), os.path.join(d, "out"), "--recall",
                       "--align", "full")
        t = st["time_seconds"]
        naive_t = c_naive * n ** 2
        md.append(f"| {n:,} | {st['naive_comparisons']:,} | {st['comparisons']:,} | "
                  f"{100 * st['comparisons'] / st['naive_comparisons']:.3f}% | "
                  f"{st['comparisons'] / n:.1f} | {100 * st['candidate_recall']:.1f}% | "
                  f"{t['minimizer index']:.1f} s | {t['candidate generation']:.1f} s | "
                  f"{t['overlap alignment']:.1f} s | {t['total']:.1f} s | "
                  f"{naive_t / 3600:,.1f} h | {st['peak_memory_MB']:.0f} MB |")
        print(md[-1], flush=True)

    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    print(text)
    return text


def faza4(bench_index="bench_index", out="bench_band", sizes=(5000, 20000, 50000, 100000)):
    """Banded vs full DP: band-width study and scalability."""
    from .index import _align_candidates
    from .naive import greedy_merge
    from .overlap import classify

    os.makedirs(out, exist_ok=True)
    md = []

    # ---- A. band width (20,000 reads) -------------------------------------------
    data = os.path.join(bench_index, "scale_n20000", "data", "reads.fastq")
    reads = read_reads(data)
    idx = MinimizerIndex(reads, 15, 5)
    A, B, S, D, C, _ = candidate_pairs(reads, idx)
    lens = reads.lengths()

    def run(banded, bw_min, err):
        t0 = time.perf_counter()
        R, cells = _align_candidates(reads.codes, reads.offsets, A, B, S, D, banded, bw_min, err)
        dt = time.perf_counter() - t0
        ovl = classify(lens, A, B, S, R[:, 0], R[:, 1], R[:, 2], R[:, 3], R[:, 4], 40, 0.08)
        contigs, _ = greedy_merge(reads, ovl)
        from .evaluate import n50
        return R, cells, dt, ovl, len(contigs), n50([len(c) for c in contigs])

    _align_candidates(reads.codes[:0], reads.offsets[:1], A[:0], B[:0], S[:0], D[:0], True, 8, 0.0)
    Rf, cf, tf, of, ncf, n50f = run(False, 0, 0.0)
    md += ["### A. Gjerësia e brezit (20,000 lexime, 332,078 kandidatë)", "",
           "| Brezi (gjysmë-gjerësia) | Qeliza DP | % e DP-së së plotë | Koha | Përshpejtimi | "
           "Rezultat identik me DP-në e plotë | Mbivendosje të pranuara | Contigs | N50 |",
           "|" + "---|" * 9,
           f"| DP i plotë | {cf / 1e6:,.0f} M | 100% | {tf:.1f} s | 1.0× | 100% | {len(of):,} | "
           f"{ncf} | {n50f:,} |"]
    for label, bw_min, err in [("2", 2, 0.0), ("4", 4, 0.0), ("8", 8, 0.0), ("12", 12, 0.0),
                               ("20 = 8 + 0.08·L (parazgjedhja)", 8, 0.08), ("32", 32, 0.0),
                               ("64", 64, 0.0)]:
        R, c, dt, o, nc, nn = run(True, bw_min, err)
        same = float((R == Rf).all(axis=1).mean())
        md.append(f"| {label} | {c / 1e6:,.0f} M | {100 * c / cf:.1f}% | {dt:.1f} s | {tf / dt:.1f}× | "
                  f"{100 * same:.2f}% | {len(o):,} | {nc} | {nn:,} |")
        print(md[-1], flush=True)

    # ---- B. scalability: banded vs full ---------------------------------------------
    md += ["", "### B. Shkallëzueshmëria: DP me brez (Faza 4) vs. DP i plotë (Faza 3)", "",
           "| Lexime | Qeliza DP (plotë → brez) | Alignment (plotë → brez) | Përshpejtimi i alignment-it | "
           "Totali (Faza 3 → Faza 4) | Mbivendosje (plotë / brez) | Memoria |", "|" + "---|" * 7]
    for n in sizes:
        d = os.path.join(bench_index, f"scale_n{n}")
        with open(os.path.join(d, "out", "stats.json")) as fh:
            full = json.load(fh)
        st = _assemble(os.path.join(d, "data", "reads.fastq"), os.path.join(out, f"n{n}"))
        cf = full["reads"] and None
        tf_al = full["time_seconds"].get("overlap alignment",
                                         full["time_seconds"].get(
                                             "overlap alignment (full DP on candidates)"))
        tb_al = st["time_seconds"]["overlap alignment"]
        L = 150
        cells_full = full["comparisons"] * L * L
        md.append(f"| {n:,} | ~{cells_full / 1e9:,.1f} B → {st['index']['dp_cells'] / 1e9:,.2f} B | "
                  f"{tf_al:.1f} s → {tb_al:.1f} s | {tf_al / tb_al:.1f}× | "
                  f"{full['time_seconds']['total']:.1f} s → {st['time_seconds']['total']:.1f} s | "
                  f"{full['overlaps']:,} / {st['overlaps']:,} | {st['peak_memory_MB']:.0f} MB |")
        print(md[-1], flush=True)

    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    print(text)
    return text


def faza5(bench_index="bench_index", out="bench_graph", sizes=(5000, 20000, 50000, 100000)):
    """Graph simplification ablation, max-candidates study, scaling, figure."""
    os.makedirs(out, exist_ok=True)
    md = []
    data = os.path.join(bench_index, "scale_n20000", "data")
    reads_fq = os.path.join(data, "reads.fastq")
    truth = ["--truth-genome", os.path.join(data, "sample.fasta"), "--recall"]

    # ---- A. what each simplification step does -----------------------------------
    md += ["### A. Hapat e thjeshtimit (20,000 lexime)", "",
           "| Varianti | Nyje | Brinjë | Nyje me degëzim | Brinjë të rreme | Contigs | N50 | "
           "Contigs të gabuar | Identiteti | Koha e grafit |", "|" + "---|" * 10]
    variants = [("pa graf (greedy si në Fazën 2)", ["--no-graph"]),
                ("+ heqja e të përmbajturve", ["--max-degree", "0", "--no-transitive", "--no-tips"]),
                ("+ kufiri i shkallës (8)", ["--no-transitive", "--no-tips"]),
                ("+ reduktimi tranzitiv", ["--no-tips"]),
                ("+ heqja e tips (grafi i plotë)", [])]
    for label, opts in variants:
        st = _assemble(reads_fq, os.path.join(out, "ablation"), *truth, *opts)
        g = st.get("graph", {})
        nodes = g.get("nodes", 2 * st["reads"])
        md.append(f"| {label} | {nodes:,} | {g.get('edges_final', st.get('dovetail_edges', 0)):,} | "
                  f"{g.get('branching_nodes', '–')} | {g.get('false_edges', '–')} | {st['contigs']} | "
                  f"{st['n50']:,} | {st['misassembled_contigs']} | {100 * st['contig_identity']:.2f}% | "
                  f"{st['time_seconds'].get('overlap graph', st['time_seconds'].get('greedy merge')):.3f} s |")
        print(md[-1], flush=True)

    # ---- B. candidates per class (interaction with Faza 3) -------------------------
    md += ["", "### B. Kandidatët për klasë (Faza 3) dhe vazhdimësia (20,000 lexime)", "",
           "| Kandidatë/klasë | Krahasime | Alignment | Contigs | N50 | Më i gjati | Identiteti |",
           "|" + "---|" * 7]
    for mc in (12, 16, 20, 24, 32, 48):
        st = _assemble(reads_fq, os.path.join(out, f"mc{mc}"), *truth, "--max-candidates", str(mc))
        md.append(f"| {mc} | {st['comparisons']:,} | {st['time_seconds']['overlap alignment']:.1f} s | "
                  f"{st['contigs']} | {st['n50']:,} | {st['longest_contig']:,} | "
                  f"{100 * st['contig_identity']:.2f}% |")
        print(md[-1], flush=True)

    # ---- C. scaling of the graph stage --------------------------------------------
    md += ["", "### C. Shkallëzueshmëria e grafit", "",
           "| Lexime | Të përmbajtur | Nyje | Brinjë (fillim → fund) | Nyje me degëzim | Brinjë të rreme | "
           "Koha e grafit | Koha totale | Contigs | N50 | Memoria |", "|" + "---|" * 11]
    for n in sizes:
        d = os.path.join(bench_index, f"scale_n{n}", "data")
        st = _assemble(os.path.join(d, "reads.fastq"), os.path.join(out, f"n{n}"), "--recall")
        g = st["graph"]
        md.append(f"| {n:,} | {g['contained_reads']:,} | {g['nodes']:,} | {g['edges_initial']:,} → "
                  f"{g['edges_final']:,} | {g['branching_nodes']:,} | {g['false_edges']} | "
                  f"{st['time_seconds']['overlap graph']:.2f} s | {st['time_seconds']['total']:.1f} s | "
                  f"{st['contigs']} | {st['n50']:,} | {st['peak_memory_MB']:.0f} MB |")
        print(md[-1], flush=True)

    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    graph_figure(os.path.join(bench_index, "scale_n5000", "data", "reads.fastq"),
                 os.path.join("results", "faza5_graph.png"))
    print(text)
    return text


def graph_figure(reads_fq, png, window=(2000, 3200)):
    """Draw the overlap graph of one genome window before and after simplification.
    x = true genome position of each read (simulated data)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from .graph import OverlapGraph
    from .index import indexed_overlaps
    from .evaluate import true_edges

    reads = read_reads(reads_fq)
    ovl, _ = indexed_overlaps(reads)
    start = np.array([int(nm.split("_")[1][3:]) for nm in reads.names])
    plus = np.array([nm.split("_")[2][0] == "+" for nm in reads.names])
    steps = [("Grafi fillestar (pas heqjes së të përmbajturve)",
              dict(max_degree=0, transitive=False, tips=False)),
             ("Pas kufirit të shkallës + reduktimit tranzitiv",
              dict(transitive=True, tips=False)),
             ("Pas heqjes së tips (grafi përfundimtar)", dict())]
    fig, axes = plt.subplots(len(steps), 1, figsize=(13, 9), sharex=True)
    for ax, (title, kw) in zip(axes, steps):
        G = OverlapGraph(reads, ovl, **kw)
        nodes = np.nonzero(~G.contained)[0]
        sel = nodes[(start[nodes] >= window[0]) & (start[nodes] <= window[1])]
        sel = sel[np.argsort(start[sel])]
        y = {r: (i % 6) for i, r in enumerate(sel)}
        e, ok = true_edges(G)
        shown = 0
        for ei, good in zip(e, ok):
            u, v = G.src[ei], G.dst[ei]
            # draw each overlap once, in the orientation that reads the genome forwards
            forwards = bool(plus[u >> 1]) != bool(u & 1)
            if not forwards or (u >> 1) not in y or (v >> 1) not in y:
                continue
            p, q = (start[u >> 1], y[u >> 1]), (start[v >> 1], y[v >> 1])
            ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.6,
                                         color="#2b6cb0" if good else "#d9480f",
                                         alpha=0.55, connectionstyle="arc3,rad=0.25"))
            shown += 1
        ax.scatter([start[r] for r in sel], [y[r] for r in sel], s=14, color="#222", zorder=3)
        ax.set_title(f"{title}: {shown} brinjë në këtë dritare", fontsize=10, loc="left")
        ax.set_yticks([])
        ax.set_ylim(-1, 6.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("Pozicioni i vërtetë në gjenom (bp)  •  blu = brinjë e saktë, "
                        "portokalli = brinjë e rreme")
    fig.tight_layout()
    fig.savefig(png, dpi=140)


def faza6(bench_index="bench_index", out="bench_layout"):
    """Repeat-aware layout: dominance sweep, tips, repeat-rich genome."""
    os.makedirs(out, exist_ok=True)
    md = []

    def row(st, label):
        ident = st.get("contig_identity")
        return (f"| {label} | {st['contigs']} | {st['n50']:,} | {st['n50_corrected']:,} | "
                f"{st['misjoins']} | {st['chimeric_contigs']} | "
                f"{'–' if ident is None else f'{100 * ident:.2f}%'} | "
                f"{st['graph']['ambiguous_edges_skipped']} |")

    head = ("| {} | Contigs | N50 | N50 i korrigjuar | Bashkime të gabuara | Contigs kimerikë | "
            "Identiteti | Brinjë të paqarta të anashkaluara |")

    # ---- A. dominance sweep -------------------------------------------------------
    for n in (20000, 100000):
        d = os.path.join(bench_index, f"scale_n{n}", "data")
        md += ["", f"### A. Pragu i dominancës ({n:,} lexime)", "", head.format("Dominanca"),
               "|" + "---|" * 8]
        for dm in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
            st = _assemble(os.path.join(d, "reads.fastq"), os.path.join(out, f"n{n}_d{dm}"),
                           "--truth-genome", os.path.join(d, "sample.fasta"),
                           "--dominance", str(dm))
            label = {0.0: "0 (greedy i thjeshtë)", 0.2: "**0.2 (parazgjedhja)**",
                     1.0: "1 (ndërpritet te çdo degëzim)"}.get(dm, str(dm))
            md.append(row(st, label))
            print(md[-1], flush=True)

    # ---- B. tips x dominance ---------------------------------------------------------
    d = os.path.join(bench_index, "scale_n20000", "data")
    md += ["", "### B. Heqja e tips dhe rregulli i përsëritjeve (20,000 lexime)", "",
           head.format("Varianti"), "|" + "---|" * 8]
    for label, opts in [("greedy, pa tips", ["--dominance", "0", "--no-tips"]),
                        ("greedy, me tips", ["--dominance", "0"]),
                        ("dominanca 0.2, pa tips", ["--no-tips"]),
                        ("dominanca 0.2, me tips", [])]:
        st = _assemble(os.path.join(d, "reads.fastq"), os.path.join(out, "tips"),
                       "--truth-genome", os.path.join(d, "sample.fasta"), *opts)
        md.append(row(st, label))
        print(md[-1], flush=True)

    # ---- C. repeat-rich genome -------------------------------------------------------
    md += ["", "### C. Gjenom me shumë përsëritje (100 kb, 30 kopje × 500 bp, 1% ndryshim)", "",
           head.format("Varianti"), "|" + "---|" * 8]
    rd = os.path.join(out, "repeats", "data")
    simulate(rd, genome_length=100_000, n_reads=20000, repeat_count=30, repeat_len=500,
             repeat_divergence=0.01, seed=11)
    for label, dm in [("greedy i thjeshtë", "0"), ("dominanca 0.2", "0.2"),
                      ("ndërpritet te çdo degëzim", "1")]:
        st = _assemble(os.path.join(rd, "reads.fastq"), os.path.join(out, "repeats", dm),
                       "--truth-genome", os.path.join(rd, "sample.fasta"), "--dominance", dm)
        md.append(row(st, label))
        print(md[-1], flush=True)

    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    print(text)
    return text


def faza7(bench_index="bench_index", out="bench_consensus"):
    """Consensus polishing: rounds, quality weighting vs coverage, true
    differences kept, scalability."""
    from .evaluate import contig_accuracy
    from .seqio import encode
    os.makedirs(out, exist_ok=True)
    md = []
    pct = lambda x: f"{100 * x:.3f}%"   # noqa: E731

    # ---- A. rounds on 20K reads ------------------------------------------------------
    d = os.path.join(bench_index, "scale_n20000", "data")
    st = _assemble(os.path.join(d, "reads.fastq"), os.path.join(out, "rounds"),
                   "--truth-genome", os.path.join(d, "sample.fasta"), "--polish", "3",
                   "--polish-trace")
    md += ["### A. Raundet e konsensusit (20,000 lexime, mbulim 30×)", "",
           "| Raundi | Lexime të hartëzuara | Identiteti mesatar i hartëzimit | Zëvendësime | "
           "Baza të fshira | Baza të shtuara | Koha (s) | Identiteti i contig-ëve | Gabime / 10 kb |",
           "|" + "---|" * 9,
           f"| draft (Faza 6) | – | – | – | – | – | – | {pct(st['draft_identity'])} | "
           f"{1e4 * (1 - st['draft_identity']):.1f} |"]
    for r in st["polish"]:
        md.append(f"| {r['round']} | {pct(r['mapped_fraction'])} | "
                  f"{pct(r['mean_mapping_identity'])} | {r['substitutions']} | "
                  f"{r['deleted_bases']} | {r['inserted_bases']} | {r['seconds']:.1f} | "
                  f"{pct(r['contig_identity'])} | {1e4 * (1 - r['contig_identity']):.1f} |")
    print("\n".join(md), flush=True)

    # ---- B. true differences survive: compare with sample AND reference -------------
    from .seqio import read_fasta
    ctg = [encode(s) for _, s in read_fasta(os.path.join(out, "rounds", "contigs.fasta"))]
    tot = sum(len(c) for c in ctg)
    e_s = sum(a["edits"] for a in contig_accuracy(ctg, read_fasta(os.path.join(d, "sample.fasta"))[0][1]))
    e_r = sum(a["edits"] for a in contig_accuracy(ctg, read_fasta(os.path.join(d, "reference.fasta"))[0][1]))
    with open(os.path.join(d, "truth_mutations.tsv")) as fh:
        n_mut = sum(1 for _ in fh) - 1
    md += ["", "### B. Konsensusi i ruan ndryshimet e vërteta (20,000 lexime)", "",
           "| Krahasuar me | Gabime (edit distance) | Identiteti |", "|---|---|---|",
           f"| gjenomin e mostrës (e vërteta) | {e_s} | {pct(1 - e_s / tot)} |",
           f"| gjenomin referencë | {e_r} | {pct(1 - e_r / tot)} |",
           "", f"Mutacione të vërteta në mostër: {n_mut}"]
    print("\n".join(md[-7:]), flush=True)

    # ---- C. quality weighting vs coverage / error rate -------------------------------
    md += ["", "### C. Votimi i peshuar me cilësinë vs. votimi i thjeshtë (gjenom 100 kb)", "",
           "| Të dhënat | Draft | Votim i thjeshtë | Votim me cilësi phred | "
           "Gabime/10 kb (thjeshtë → phred) |", "|---|---|---|---|---|"]
    sets = [("30×, gabime 1.2%", d)]
    for cov, sub, label in [(10, 0.008, "10×, gabime 1.2%"), (6, 0.008, "6×, gabime 1.2%"),
                            (10, 0.03, "10×, gabime 3.4%")]:
        sd = os.path.join(out, f"cov{cov}_sub{sub}", "data")
        simulate(sd, genome_length=100_000, coverage=cov, sub_rate=sub, seed=21)
        sets.append((label, sd))
    for label, sd in sets:
        res = {}
        for q in ("plain", "phred"):
            extra = ["--no-quality"] if q == "plain" else []
            res[q] = _assemble(os.path.join(sd, "reads.fastq"), os.path.join(out, "q", q),
                               "--truth-genome", os.path.join(sd, "sample.fasta"),
                               "--polish-trace", *extra)
        di, pl, ph = (res["plain"]["draft_identity"], res["plain"]["contig_identity"],
                      res["phred"]["contig_identity"])
        md.append(f"| {label} | {pct(di)} | {pct(pl)} | {pct(ph)} | "
                  f"{1e4 * (1 - pl):.1f} → {1e4 * (1 - ph):.1f} |")
        print(md[-1], flush=True)

    # ---- D. scalability --------------------------------------------------------------
    md += ["", "### D. Shkallëzueshmëria (2 raunde)", "",
           "| Lexime | Koha e mbivendosjeve (s) | Koha e konsensusit (s) | Koha totale (s) | "
           "Lexime të hartëzuara | Qeliza DP / raund | Memoria (MB) |", "|" + "---|" * 7]
    for n in (5000, 20000, 50000, 100000):
        dd = os.path.join(bench_index, f"scale_n{n}", "data")
        st = _assemble(os.path.join(dd, "reads.fastq"), os.path.join(out, f"scale_n{n}"))
        t = st["time_seconds"]
        md.append(f"| {n:,} | {t['overlap alignment'] + t['candidate generation']:.1f} | "
                  f"{t['consensus polishing']:.1f} | {t['total']:.1f} | "
                  f"{pct(st['reads_mapped_to_contigs'])} | {st['polish'][0]['dp_cells']:,} | "
                  f"{st['peak_memory_MB']:.0f} |")
        print(md[-1], flush=True)

    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    return text


def faza8(bench_index="bench_index", out="bench_variants"):
    """Variant calling: accuracy vs. scale, contribution of the earlier phases,
    filter thresholds and where the missed mutations go."""
    os.makedirs(out, exist_ok=True)
    md = []
    pct = lambda x: f"{100 * x:.1f}%"   # noqa: E731

    def run(data, name, *extra):
        return _assemble(os.path.join(data, "reads.fastq"), os.path.join(out, name),
                         "--reference", os.path.join(data, "reference.fasta"),
                         "--truth-mutations", os.path.join(data, "truth_mutations.tsv"), *extra)

    def cells(st):
        t = st["variants"]["truth"]
        return (f"{t['true_mutations']} | {t['called']} | {t['true_positives']} | "
                f"{t['false_positives']} | {t['false_negatives']} | **{pct(t['precision'])}** | "
                f"**{pct(t['recall'])}** | **{pct(t['f1'])}**")

    head = "| {} | Mutacione të vërteta | Thirrje PASS | TP | FP | FN | Precision | Recall | F1 |"
    hm = os.path.join(out, "high_mut", "data")
    simulate(hm, genome_length=200_000, coverage=30, snp_rate=0.005, indel_rate=0.001, seed=31)
    lc = os.path.join(out, "low_cov", "data")
    simulate(lc, genome_length=200_000, coverage=10, snp_rate=0.005, indel_rate=0.001, seed=31)
    datasets = [(f"{n // 1000}K lexime (30×)", os.path.join(bench_index, f"scale_n{n}", "data"))
                for n in (20000, 50000, 100000)]
    datasets += [("200 kb, 6× më shumë mutacione (30×)", hm),
                 ("200 kb, 6× më shumë mutacione (10×)", lc)]

    # ---- A. accuracy over data sets ----------------------------------------------------
    md += ["### A. Saktësia e mutacioneve", "", head.format("Të dhënat") +
           " Koha e thirrjes (s) |", "|" + "---|" * 10]
    main = {}
    for label, d in datasets:
        st = run(d, "A_" + os.path.basename(os.path.dirname(d)))
        main[label] = st
        md.append(f"| {label} | {cells(st)} | {st['time_seconds']['variant calling']:.1f} |")
        print(md[-1], flush=True)

    # ---- B. where do the missed mutations go? -------------------------------------------
    md += ["", "### B. Pse humbet një mutacion (FN)", "",
           "| Të dhënat | FN | jashtë contig-ëve / në skaj | thirrur por LowQual | nuk u thirr |",
           "|---|---|---|---|---|"]
    for label, st in main.items():
        t = st["variants"]["truth"]
        tp_all = round(t["all_calls"]["recall"] * t["true_mutations"])
        outside = t["true_mutations"] - t["detectable"]
        low = tp_all - t["true_positives"]
        md.append(f"| {label} | {t['false_negatives']} | {outside} | {low} | "
                  f"{max(t['false_negatives'] - outside - low, 0)} |")
    print("\n".join(md[-len(main) - 4:]), flush=True)

    # ---- C. contribution of the earlier phases -------------------------------------------
    md += ["", "### C. Kontributi i fazave të mëparshme (200 kb, 6× më shumë mutacione, 30×)", "",
           head.format("Pipeline"), "|" + "---|" * 9]
    for label, opts in [("i plotë (Faza 3–8)", []),
                        ("pa konsensus (Faza 7 e hequr)", ["--polish", "0"]),
                        ("pa rregullin e përsëritjeve (greedy i thjeshtë)", ["--dominance", "0"]),
                        ("pa filtër (edhe LowQual)", ["--min-depth", "0", "--min-af", "0"])]:
        st = run(hm, "C", *opts)
        md.append(f"| {label} | {cells(st)} |")
        print(md[-1], flush=True)

    # ---- D. filter thresholds -----------------------------------------------------------
    for label, d in datasets[3:]:
        md += ["", f"### D. Pragjet e filtrit — {label}", "",
               "| min_depth | min_af | Precision | Recall | F1 |", "|---|---|---|---|---|"]
        for dep, af in [(0, 0.0), (3, 0.5), (5, 0.6), (8, 0.6), (5, 0.8), (10, 0.8)]:
            st = run(d, "D", "--min-depth", str(dep), "--min-af", str(af))
            t = st["variants"]["truth"]
            mark = "**" if (dep, af) == (5, 0.6) else ""
            md.append(f"| {mark}{dep}{mark} | {mark}{af}{mark} | {pct(t['precision'])} | "
                      f"{pct(t['recall'])} | {pct(t['f1'])} |")
            print(md[-1], flush=True)

    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    return text


# ============================================================================ Faza 9-10
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2 = "#191919", "#666666"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2)


def _full(data, out, *extra):
    """Whole pipeline with every evaluation switched on."""
    return _assemble(os.path.join(data, "reads.fastq"), out,
                     "--truth-genome", os.path.join(data, "sample.fasta"),
                     "--reference", os.path.join(data, "reference.fasta"),
                     "--truth-mutations", os.path.join(data, "truth_mutations.tsv"), *extra)


def faza9(bench_index="bench_index", out="bench_eval"):
    """Evaluation: the anchor-based identity vs. exact Myers, and the full set
    of statistics on 20K and 100K reads."""
    from .evaluate import contig_accuracy
    from .report import genome_alignment_stats
    from .seqio import encode, read_fasta
    os.makedirs(out, exist_ok=True)
    md = ["### A. Identiteti me ankora (Faza 9) vs. kërkimi i saktë Myers (Faza 2)", "",
          "| Të dhënat | Contig-ë | Distanca e editimit (Myers) | Distanca e editimit (ankora) | "
          "Koha Myers (s) | Koha me ankora (s) |", "|---|---|---|---|---|---|"]
    for n in (5000, 20000):
        d = os.path.join(bench_index, f"scale_n{n}", "data")
        st = _assemble(os.path.join(d, "reads.fastq"), os.path.join(out, f"n{n}"))
        g = read_fasta(os.path.join(d, "sample.fasta"))[0][1]
        cs = [encode(s) for _, s in read_fasta(os.path.join(out, f"n{n}", "contigs.fasta"))]
        t0 = time.perf_counter()
        e_m = sum(a["edits"] for a in contig_accuracy(cs, g))
        t1 = time.perf_counter()
        e_a = genome_alignment_stats(cs, encode(g))["edit_distance"]
        t2 = time.perf_counter()
        md.append(f"| {n // 1000}K lexime | {len(cs)} | {e_m} | {e_a} | {t1 - t0:.2f} | {t2 - t1:.2f} |")
        print(md[-1], flush=True)
    md += ["", "### B. Të gjitha statistikat e kërkuara", "",
           "| Statistika | 20K lexime | 100K lexime |", "|---|---|---|"]
    sts = [_full(os.path.join(bench_index, f"scale_n{n}", "data"), os.path.join(out, f"full_n{n}"))
           for n in (20000, 100000)]
    rows = [
        ("Lexime", lambda s: f"{s['reads']:,}"),
        ("Gjatësia mesatare / cilësia mesatare phred",
         lambda s: f"{s['mean_read_length']:.1f} bp / Q{s['mean_phred_quality']:.1f}"),
        ("Krahasime (kandidatë) / naive n(n−1)",
         lambda s: f"{s['comparisons']:,} / {s['naive_comparisons']:,} "
                   f"({100 * s['comparisons'] / s['naive_comparisons']:.3f}%)"),
        ("Mbivendosje / identiteti mesatar", lambda s: f"{s['overlaps']:,} / "
                                                       f"{100 * s['average_overlap_identity']:.2f}%"),
        ("Lexime në layout / të përfshira në contig-ë",
         lambda s: f"{100 * s['reads_in_layout'] / s['reads']:.1f}% / "
                   f"{100 * s['reads_mapped_to_contigs']:.2f}%"),
        ("Contig-ë / N50 / më i gjati", lambda s: f"{s['contigs']} / {s['n50']:,} / {s['longest_contig']:,}"),
        ("N50 i korrigjuar / bashkime të gabuara", lambda s: f"{s['n50_corrected']:,} / {s['misjoins']}"),
        ("Pjesa e gjenomit e mbuluar / dyfishimi",
         lambda s: f"{100 * s['evaluation']['genome_fraction']:.2f}% / {s['evaluation']['duplication_ratio']:.3f}"),
        ("Distanca e editimit / identiteti",
         lambda s: f"{s['evaluation']['edit_distance']:,} / {100 * s['evaluation']['identity']:.3f}%"),
        ("Mutacione: TP / të vërteta",
         lambda s: f"{s['variants']['truth']['true_positives']} / {s['variants']['truth']['true_mutations']}"),
        ("Mutacione: precision / recall / F1",
         lambda s: "{:.1f}% / {:.1f}% / {:.1f}%".format(*(100 * s['variants']['truth'][k]
                                                          for k in ('precision', 'recall', 'f1')))),
        ("Koha totale / memoria maksimale",
         lambda s: f"{s['time_seconds']['total']:.1f} s / {s['peak_memory_MB']:.0f} MB"),
    ]
    for name, f in rows:
        md.append(f"| {name} | {f(sts[0])} | {f(sts[1])} |")
    md += ["", "Koha sipas fazave (100K lexime):", "", "| Faza | Sekonda | % |", "|---|---|---|"]
    t = sts[1]["time_seconds"]
    for k, v in t.items():
        if k != "total":
            md.append(f"| {k} | {v:.2f} | {100 * v / t['total']:.1f}% |")
    text = "\n".join(md) + "\n"
    print(text)
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    return text


def faza10(bench_index="bench_index", out="bench_scale"):
    """Scalability 1K -> 100K, ablation of the algorithms, parameters,
    coverage and error-rate sensitivity, figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    md = []
    pct = lambda x: f"{100 * x:.2f}%"   # noqa: E731
    naive_c = 775_736 / 100_000 ** 2      # Faza 2 fit: t = c * n^2

    def q(st):
        v = st["variants"]["truth"]
        return (f"{st['contigs']} | {st['n50']:,} | {st['n50_corrected']:,} | {st['misjoins']} | "
                f"{pct(st['evaluation']['identity'])} | {pct(st['evaluation']['genome_fraction'])} | "
                f"{100 * v['f1']:.1f}%")

    qhead = "Contig-ë | N50 | N50 i korr. | Bashkime të gabuara | Identiteti | Gjenomi i mbuluar | F1 mutacionet"

    # ---- A. scalability ----------------------------------------------------------------
    sizes = (1000, 5000, 20000, 50000, 100000)
    d1 = os.path.join(bench_index, "scale_n1000", "data")
    if not os.path.exists(os.path.join(d1, "reads.fastq")):
        simulate(d1, genome_length=5000, n_reads=1000, seed=7)
    md += ["### A. Shkallëzueshmëria (pipeline i plotë)", "",
           f"| Lexime | Krahasime | % e naive | Koha (s) | Koha naive (ekstrapoluar) | Memoria (MB) | {qhead} |",
           "|" + "---|" * 13]
    scal = []
    for n in sizes:
        st = _full(os.path.join(bench_index, f"scale_n{n}", "data"), os.path.join(out, f"A_n{n}"))
        scal.append(st)
        nv = naive_c * n * n
        md.append(f"| {n:,} | {st['comparisons']:,} | {100 * st['comparisons'] / st['naive_comparisons']:.3f}% | "
                  f"{st['time_seconds']['total']:.1f} | {nv:,.0f} s ({nv / 3600:.1f} h) | "
                  f"{st['peak_memory_MB']:.0f} | {q(st)} |")
        print(md[-1], flush=True)
    n_arr = np.array(sizes, float)
    t_arr = np.array([s["time_seconds"]["total"] for s in scal])
    slope = np.polyfit(np.log(n_arr[1:]), np.log(t_arr[1:]), 1)[0]
    md += ["", f"Pjerrësia log-log e kohës (5K→100K): **{slope:.2f}** "
               "(1 = lineare, 2 = kuadratike si naive)."]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.loglog(n_arr, naive_c * n_arr ** 2, color=SERIES[1], lw=2, ls="--", label="naive O(n²) (Faza 2, ekstrapoluar)")
    ax.loglog(n_arr, t_arr, color=SERIES[0], lw=2, marker="o", ms=8, label="pipeline i plotë (matur)")
    ax.annotate(f"{t_arr[-1]:.0f} s", (n_arr[-1], t_arr[-1]), textcoords="offset points", xytext=(-10, -16),
                color=INK, ha="right")
    ax.annotate(f"{naive_c * n_arr[-1] ** 2 / 3600:.0f} orë", (n_arr[-1], naive_c * n_arr[-1] ** 2),
                textcoords="offset points", xytext=(-10, 4), color=INK, ha="right")
    _style(ax, "Koha totale", "lexime", "sekonda (log)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax = axes[1]
    ax.plot(n_arr / 1000, [s["peak_memory_MB"] for s in scal], color=SERIES[0], lw=2, marker="o", ms=8)
    _style(ax, "Memoria maksimale", "mijë lexime", "MB")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scalability.png"), dpi=150)
    plt.close(fig)

    # ---- B. ablation -------------------------------------------------------------------
    steps = [("Indeksi + DP i plotë + bashkim lakmitar", ["--align", "full", "--no-graph", "--polish", "0"]),
             ("+ DP me brez", ["--no-graph", "--polish", "0"]),
             ("+ grafi i thjeshtuar", ["--dominance", "0", "--polish", "0"]),
             ("+ rregulli i përsëritjeve", ["--polish", "0"]),
             ("+ konsensusi (pipeline i plotë)", [])]
    for n in (20000, 100000):
        d = os.path.join(bench_index, f"scale_n{n}", "data")
        nv = naive_c * n * n
        md += ["", f"### B. Ablation — kontributi i secilit algoritëm ({n // 1000}K lexime)", "",
               f"| Hapi | Koha (s) | {qhead} |", "|" + "---|" * 9,
               f"| Naive O(n²) (Faza 2) | ~{nv:,.0f} ({nv / 3600:.1f} h, ekstrapoluar) | – | – | – | – | – | – | – |"]
        for label, opts in steps:
            st = _full(d, os.path.join(out, "B"), *opts)
            md.append(f"| {label} | {st['time_seconds']['total']:.1f} | {q(st)} |")
            print(md[-1], flush=True)

    # ---- C. parameters -----------------------------------------------------------------
    d = os.path.join(bench_index, "scale_n20000", "data")
    md += ["", "### C. Parametrat (20K lexime; parazgjedhjet me të trasha)", "",
           f"| Parametri | Koha (s) | Krahasime | {qhead} |", "|" + "---|" * 10]
    for name, flag, vals, default in [("k", "--k", (13, 15, 17, 19), 15),
                                      ("min_overlap", "--min-overlap", (30, 40, 60, 80), 40),
                                      ("max_error", "--max-error", (0.04, 0.06, 0.08, 0.12), 0.08)]:
        for v in vals:
            st = _full(d, os.path.join(out, "C"), flag, str(v))
            lab = f"**{name} = {v}**" if v == default else f"{name} = {v}"
            md.append(f"| {lab} | {st['time_seconds']['total']:.1f} | {st['comparisons']:,} | {q(st)} |")
            print(md[-1], flush=True)

    # ---- D. coverage and error rate ----------------------------------------------------
    cov_rows, err_rows = [], []
    md += ["", "### D. Mbulimi (gjenom 100 kb, gabime 1.2%)", "",
           f"| Mbulimi | Lexime | {qhead} |", "|" + "---|" * 9]
    for cov in (5, 10, 15, 20, 30, 50):
        dd = os.path.join(out, "D", f"cov{cov}", "data")
        simulate(dd, genome_length=100_000, coverage=cov, seed=41)
        st = _full(dd, os.path.join(out, "D", f"cov{cov}", "out"))
        cov_rows.append((cov, st))
        md.append(f"| {cov}× | {st['reads']:,} | {q(st)} |")
        print(md[-1], flush=True)
    md += ["", "### E. Shkalla e gabimeve të sekuencimit (gjenom 100 kb, 30×)", "",
           f"| Gabime | {qhead} |", "|" + "---|" * 8]
    for e in (0.005, 0.012, 0.02, 0.03, 0.05):
        dd = os.path.join(out, "E", f"err{e}", "data")
        simulate(dd, genome_length=100_000, coverage=30, sub_rate=e * 2 / 3, ins_rate=e / 6,
                 del_rate=e / 6, seed=43)
        st = _full(dd, os.path.join(out, "E", f"err{e}", "out"))
        err_rows.append((e, st))
        md.append(f"| {100 * e:.1f}% | {q(st)} |")
        print(md[-1], flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, rows, xl, xs in [(axes[0], cov_rows, "mbulimi (×)", 1), (axes[1], err_rows, "gabime sekuencimi (%)", 100)]:
        x = [r[0] * xs for r in rows]
        ax.plot(x, [100 * r[1]["evaluation"]["genome_fraction"] for r in rows], color=SERIES[0], lw=2,
                marker="o", ms=8, label="gjenomi i mbuluar")
        ax.plot(x, [100 * r[1]["variants"]["truth"]["f1"] for r in rows], color=SERIES[1], lw=2,
                marker="s", ms=8, label="F1 i mutacioneve")
        ax.plot(x, [100 * r[1]["evaluation"]["identity"] for r in rows], color=SERIES[2], lw=2,
                marker="^", ms=8, label="identiteti i contig-ëve")
        ax.set_ylim(0, 102)
        _style(ax, f"Saktësia sipas: {xl}", xl, "%")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left" if xs == 100 else "lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sensitivity.png"), dpi=150)
    plt.close(fig)

    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(text)
    return text


def faza10_adaptive(out="bench_scale"):
    """Coverage / error-rate sensitivity: fixed parameters (max_error 0.08,
    24 candidates) vs. the adaptive ones (estimated from the data).
    Rewrites sections D and E of bench_scale/results.md and sensitivity.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fixed = ["--max-error", "0.08", "--max-candidates", "24"]

    def q(st):
        return (f"{st['contigs']} | {st['n50']:,} | {st['misjoins']} | "
                f"{100 * st['evaluation']['identity']:.2f}% | "
                f"{100 * st['evaluation']['genome_fraction']:.2f}% | "
                f"{100 * st['variants']['truth']['f1']:.1f}%")

    head = ("| {} | Parametrat | max_error / kandidatë | Contig-ë | N50 | Bashkime të gabuara | "
            "Identiteti | Gjenomi i mbuluar | F1 mutacionet |")
    md = ["### D. Mbulimi (gjenom 100 kb, gabime 1.2%)", "", head.format("Mbulimi"), "|" + "---|" * 9]
    rows = {"D": [], "E": []}
    for cov in (5, 10, 15, 20, 30, 50):
        dd = os.path.join(out, "D", f"cov{cov}", "data")
        for lab, opts in (("fiks", fixed), ("**adaptiv**", [])):
            st = _full(dd, os.path.join(out, "D", f"cov{cov}", "out"), *opts)
            i = st["index"]
            md.append(f"| {cov}× | {lab} | {i['max_error']} / {i['max_candidates']} | {q(st)} |")
            rows["D"].append((cov, lab, st))
            print(md[-1], flush=True)
    md += ["", "### E. Shkalla e gabimeve të sekuencimit (gjenom 100 kb, 30×)", "",
           head.format("Gabime"), "|" + "---|" * 9]
    for e in (0.005, 0.012, 0.02, 0.03, 0.05):
        dd = os.path.join(out, "E", f"err{e}", "data")
        for lab, opts in (("fiks", fixed), ("**adaptiv**", [])):
            st = _full(dd, os.path.join(out, "E", f"err{e}", "out"), *opts)
            i = st["index"]
            div = i.get("estimated_divergence")
            md.append(f"| {100 * e:.1f}% | {lab} | {i['max_error']} / {i['max_candidates']}"
                      f"{'' if div is None or lab == 'fiks' else f' (d = {100 * div:.1f}%)'} | {q(st)} |")
            rows["E"].append((e, lab, st))
            print(md[-1], flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, xl, xs in [(axes[0], "D", "mbulimi (×)", 1), (axes[1], "E", "gabime sekuencimi (%)", 100)]:
        for lab, col, ls in (("fiks", SERIES[1], "--"), ("**adaptiv**", SERIES[0], "-")):
            r = [x for x in rows[key] if x[1] == lab]
            ax.plot([x[0] * xs for x in r], [100 * x[2]["variants"]["truth"]["f1"] for x in r],
                    color=col, lw=2, ls=ls, marker="o", ms=8,
                    label="parametra adaptivë" if lab != "fiks" else "parametra fiks (0.08 / 24)")
        ax.set_ylim(50, 101)
        _style(ax, f"F1 i mutacioneve sipas: {xl}", xl, "F1 (%)")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right" if xs == 1 else "lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sensitivity.png"), dpi=150)
    plt.close(fig)

    path = os.path.join(out, "results.md")
    text = open(path).read()
    text = text[:text.index("### D. Mbulimi")] + "\n".join(md) + "\n"
    with open(path, "w") as fh:
        fh.write(text)
    return text
