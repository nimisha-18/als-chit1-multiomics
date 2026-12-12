#!/usr/bin/env python3
import gzip
import tarfile
import pandas as pd
from collections import Counter

RAW = "/home/info/als_chit1_remediation/raw_geo"

def parse_series_matrix_meta(path):
    meta = {}
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
                key = parts[0]
                vals = parts[1:]
                meta.setdefault(key, []).append(vals)
    return meta

print("=== 1. GSE153960 METADATA & COUNT MATRIX MATCHING ===")
for gpl in ["GPL16791", "GPL24676"]:
    m = parse_series_matrix_meta(f"{RAW}/GSE153960-{gpl}_series_matrix.txt.gz")
    print(f"  {gpl}: n_samples = {len(m['!Sample_geo_accession'][0])}")
    for i, row in enumerate(m.get("!Sample_characteristics_ch1", [])):
        print(f"    char[{i}] sample0: {row[0]} | top3: {Counter(row).most_common(3)}")
    print(f"    title sample0: {m['!Sample_title'][0][0]}")

with gzip.open(f"{RAW}/GSE153960_Gene_counts_matrix_RSEM_Prudencio_et_al_2020.txt.gz", "rt") as f:
    hdr = f.readline().rstrip("\n").split("\t")
    l1 = f.readline().rstrip("\n").split("\t")
    print(f"  RSEM header cols: {len(hdr)}, first 5: {hdr[:5]}")
    print(f"  RSEM row1 len: {len(l1)}, first 5: {l1[:5]}")

print("\n=== 2. GSE124439 METADATA & RAW TAR ===")
m124 = parse_series_matrix_meta(f"{RAW}/GSE124439_series_matrix.txt.gz")
print(f"  GSE124439 n_samples = {len(m124['!Sample_geo_accession'][0])}")
for i, row in enumerate(m124.get("!Sample_characteristics_ch1", [])):
    print(f"    char[{i}] sample0: {row[0]} | top4: {Counter(row).most_common(4)}")
print(f"    title sample0: {m124['!Sample_title'][0][0]}")

with tarfile.open(f"{RAW}/GSE124439_RAW.tar", "r") as tf:
    members = tf.getmembers()
    print(f"  TAR members: {len(members)}, first 3: {[x.name for x in members[:3]]}")
    f0 = tf.extractfile(members[0])
    with gzip.open(f0, "rt") as gz:
        for _ in range(5):
            print("    ", gz.readline().rstrip("\n"))

print("\n=== 3. GSE112676 METADATA & MATRIX ===")
m112 = parse_series_matrix_meta(f"{RAW}/GSE112676_series_matrix.txt.gz")
print(f"  GSE112676 n_samples = {len(m112['!Sample_geo_accession'][0])}")
for i, row in enumerate(m112.get("!Sample_characteristics_ch1", [])):
    print(f"    char[{i}] sample0: {row[0]} | top4: {Counter(row).most_common(4)}")
with gzip.open(f"{RAW}/GSE112676_series_matrix.txt.gz", "rt", errors="ignore") as f:
    in_tbl = False
    shown = 0
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            in_tbl = True
            continue
        if in_tbl:
            print("   ", line[:120].rstrip("\n"))
            shown += 1
            if shown >= 4:
                break

print("\n=== 4. GPL6947 & HGNC CHECK ===")
with gzip.open(f"{RAW}/GPL6947.annot.gz", "rt", errors="ignore") as f:
    for line in f:
        if line.startswith("!platform_table_begin"):
            print("  GPL6947 cols:", f.readline().rstrip("\n").split("\t")[:6])
            print("  GPL6947 row1:", f.readline().rstrip("\n").split("\t")[:6])
            break

hgnc = pd.read_csv(f"{RAW}/hgnc_complete_set.txt", sep="\t", low_memory=False)
print("  HGNC shape:", hgnc.shape, "CHIT1 row:", hgnc[hgnc["symbol"] == "CHIT1"][["symbol", "ensembl_gene_id", "entrez_id"]].to_dict("records"))
