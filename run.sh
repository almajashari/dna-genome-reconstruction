#!/bin/bash
# Ekzekuton gjithë projektin me një komandë:   bash run.sh
# (Me testet:   bash run.sh test)
cd "$(dirname "$0")"

# Python-i i projektit (.venv) nëse ekziston, përndryshe python3 i sistemit
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi

# Të dhënat krijohen vetëm nëse mungojnë
if [ ! -f data/reads.fastq ]; then
    echo "== Krijimi i të dhënave (data/) =="
    $PY -m dna simulate -o data --genome-length 20000 --coverage 30
fi

echo "== Statistikat e leximeve =="
$PY -m dna stats --reads data/reads.fastq
echo
echo "== Rindërtimi i gjenomit dhe mutacionet =="
$PY -m dna assemble --reads data/reads.fastq -o out \
    --truth-genome data/sample.fasta \
    --reference data/reference.fasta \
    --truth-mutations data/truth_mutations.tsv
echo
echo "Rezultatet u ruajtën te out/  (hape out/report.md)"

if [ "$1" = "test" ]; then
    echo
    echo "== Testet =="
    for f in tests/test_faza*.py; do $PY "$f" || exit 1; done
    echo "Të gjitha testet kaluan."
fi
