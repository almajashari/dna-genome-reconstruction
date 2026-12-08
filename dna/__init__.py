"""DNA genome reconstruction from noisy sequencing reads - built phase by phase.

Faza 1: seqio.py (I/O, encoding), simulate.py (synthetic data)
Faza 2: align.py (overlap DP), overlap.py, naive.py (all-pairs baseline), evaluate.py
Faza 3: minimizer.py, index.py (minimizer index, candidate pairs), experiments.py
Faza 4: align.overlap_banded (banded DP around the minimizer diagonal)
Faza 5: graph.py (overlap graph, containment, transitive reduction, tips, GFA)
Faza 6: graph.greedy_layout(dominance) repeat-aware layout; evaluate.misjoins
Faza 7: align.semiglobal_banded, consensus.py (read mapping + quality-weighted consensus)
Faza 8: align.nw_align, variants.py (seed-chain-extend, normalisation, filters, VCF)
Faza 9: report.py (scalable evaluation, statistics, report.md)
Faza 10: index.estimate_max_error + adaptive candidate quota; experiments.faza10
Faza 11: REPORT.md
"""
__version__ = "0.1.0"
