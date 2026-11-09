#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import gzip
import os
import re
import sys
import unicodedata
from typing import Dict, List, Tuple, Optional, Set

import numpy as np
import xml.etree.ElementTree as ET

# -------------------------
# Text normalization
# -------------------------
_GREEK_MAP = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "ι": "iota", "κ": "kappa",
    "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "ο": "omicron",
    "π": "pi", "ρ": "rho", "σ": "sigma", "ς": "sigma", "τ": "tau",
    "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
    "Α": "alpha", "Β": "beta", "Γ": "gamma", "Δ": "delta", "Ε": "epsilon",
    "Ζ": "zeta", "Η": "eta", "Θ": "theta", "Ι": "iota", "Κ": "kappa",
    "Λ": "lambda", "Μ": "mu", "Ν": "nu", "Ξ": "xi", "Ο": "omicron",
    "Π": "pi", "Ρ": "rho", "Σ": "sigma", "Τ": "tau", "Υ": "upsilon",
    "Φ": "phi", "Χ": "chi", "Ψ": "psi", "Ω": "omega",
}
_punct_re = re.compile(r"[^\w\s]")  # keep letters/digits/_ and space
_ws_re = re.compile(r"\s+")


def normalize_term(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = "".join(_GREEK_MAP.get(ch, ch) for ch in s)
    s = s.lower()
    s = _punct_re.sub(" ", s)
    s = _ws_re.sub(" ", s).strip()
    return s

def _open_maybe_gzip(path: str):
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")

def _clean_descriptor_ui(s: str) -> str:
    """
    supp側では *D001561 のように先頭に '*' が付くことがあるので除去する。
    念のため空白もstrip。
    """
    return s.strip().lstrip("*")

def load_supp_term_mappings_to_descriptor_ui(supp_xml_path: str) -> Dict[str, Set[str]]:
    """
    SupplementalRecordSet (suppYYYY.xml) から
    用語（SupplementalRecordName + TermList/String） -> {DescriptorUI...} を作る。

    - レコードタグ: SupplementalRecord
    - UIタグ: SupplementalRecordUI (Cxxxxxx)
    - preferred name: SupplementalRecordName/String
    - entry terms: ConceptList/Concept/TermList/Term/String
    - mapped descriptors:
        HeadingMappedToList/HeadingMappedTo/DescriptorReferredTo/DescriptorUI
      （必要なら PharmacologicalActionList も使えるが、ここでは “HeadingMappedTo” を主に使用）
    """
    normterm2mapped_duis: Dict[str, Set[str]] = {}

    def add_term_mapping(term: str, mapped_duis: Set[str]):
        key = normalize_term(term)  # ←既存の normalize_term を使う前提
        if not key:
            return
        normterm2mapped_duis.setdefault(key, set()).update(mapped_duis)

    with _open_maybe_gzip(supp_xml_path) as f:
        # endイベントで SupplementalRecord を拾う
        context = ET.iterparse(f, events=("end",))
        for _, elem in context:
            if elem.tag != "SupplementalRecord":
                continue

            # HeadingMappedTo から DescriptorUI を回収（*を除去）
            mapped_duis: Set[str] = set()
            for dui_node in elem.findall("./HeadingMappedToList/HeadingMappedTo/DescriptorReferredTo/DescriptorUI"):
                if dui_node.text:
                    mapped_duis.add(_clean_descriptor_ui(dui_node.text))

            # preferred SCR term: SupplementalRecordName/String
            pref = elem.find("./SupplementalRecordName/String")
            if pref is not None and pref.text:
                add_term_mapping(pref.text.strip(), mapped_duis)

            # entry terms: ConceptList/Concept/TermList/Term/String
            for tnode in elem.findall("./ConceptList/Concept/TermList/Term/String"):
                if tnode.text:
                    add_term_mapping(tnode.text.strip(), mapped_duis)

            elem.clear()

    return normterm2mapped_duis

def read_lines(path: str) -> List[str]:
    xs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            x = line.strip()
            if not x or x.startswith("#"):
                continue
            xs.append(x)
    return xs


# -------------------------
# MeSH parsing
# -------------------------
def load_desc_indexes(desc_xml_path: str):
    """
    Descriptor XML (descYYYY.xml) から:
      - ui2trees: DescriptorUI(Dxxxxxx) -> [TreeNumber...]
      - normterm2duis: normalized term -> {DescriptorUI...}  (preferred + entry terms)
    """
    ui2trees: Dict[str, List[str]] = {}
    normterm2duis: Dict[str, Set[str]] = {}

    def add_term(term: str, dui: str):
        key = normalize_term(term)
        if key:
            normterm2duis.setdefault(key, set()).add(dui)

    with _open_maybe_gzip(desc_xml_path) as f:
        context = ET.iterparse(f, events=("end",))
        for _, elem in context:
            if elem.tag != "DescriptorRecord":
                continue

            dui_elem = elem.find("./DescriptorUI")
            if dui_elem is None or not dui_elem.text:
                elem.clear()
                continue
            dui = dui_elem.text.strip()

            # Preferred term
            pref_elem = elem.find("./DescriptorName/String")
            if pref_elem is not None and pref_elem.text:
                add_term(pref_elem.text.strip(), dui)

            # Entry terms
            for tnode in elem.findall("./ConceptList/Concept/TermList/Term/String"):
                if tnode.text:
                    add_term(tnode.text.strip(), dui)

            # Tree numbers
            trees = []
            for tn in elem.findall("./TreeNumberList/TreeNumber"):
                if tn.text:
                    trees.append(tn.text.strip())
            if trees:
                ui2trees[dui] = trees

            elem.clear()

    return ui2trees, normterm2duis

def merge_term_indexes(
    desc_normterm2duis: Dict[str, Set[str]],
    supp_normterm2mapped_duis: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, Set[str]]:
    """
    term -> {DescriptorUI} を統合する。
    - desc: term -> {DescriptorUI}
    - supp: term -> {mapped DescriptorUI} を追加（存在する場合）
    """
    merged: Dict[str, Set[str]] = {k: set(v) for k, v in desc_normterm2duis.items()}
    if supp_normterm2mapped_duis:
        for k, duis in supp_normterm2mapped_duis.items():
            if k not in merged:
                merged[k] = set()
            merged[k].update(duis)
    return merged


# -------------------------
# Resolution: term -> descriptor UI
# -------------------------
def resolve_terms_to_descriptor_ui(
    terms: List[str],
    normterm2duis: Dict[str, Set[str]],
    policy: str = "unique_only",  # unique_only | first
) -> Tuple[List[str], List[Optional[str]]]:
    """
    terms を DescriptorUI に解決。
    - 見つからない: term_not_found
    - 空集合（suppでtermは拾えたがmappedが無い等）: term_found_but_no_mapped_descriptor
    - 複数候補: ambiguous...
    """
    resolved: List[str] = []
    reasons: List[Optional[str]] = []

    for t in terms:
        key = normalize_term(t)
        duis = normterm2duis.get(key)

        if duis is None:
            resolved.append(t)  # placeholder
            reasons.append("term_not_found")
            continue

        if len(duis) == 0:
            resolved.append(t)
            reasons.append("term_found_but_no_mapped_descriptor")
            continue

        if len(duis) == 1:
            resolved.append(next(iter(duis)))
            reasons.append(None)
            continue

        if policy == "first":
            print(duis)
            resolved.append(sorted(duis)[0])
            reasons.append(f"ambiguous_multiple_dui_chose_first({len(duis)})")
        else:
            resolved.append(t)
            reasons.append(f"ambiguous_multiple_dui({len(duis)})")

    return resolved, reasons


def resolve_terms_to_descriptor_ui_sets(
    terms: List[str],
    normterm2duis: Dict[str, Set[str]],
) -> Tuple[List[Set[str]], List[Optional[str]]]:
    """
    terms を DescriptorUI の集合に解決する。
    - 見つからない: 空集合 + reason=term_not_found
    - termはあるが mapped が空（SCRでHeadingMappedTo無し等）: 空集合 + reason=term_found_but_no_mapped_descriptor
    - それ以外: 集合（サイズ>=1） + reason=None
    """
    resolved_sets: List[Set[str]] = []
    reasons: List[Optional[str]] = []

    for t in terms:
        key = normalize_term(t)  # 既存の normalize_term を利用
        duis = normterm2duis.get(key)

        if duis is None:
            resolved_sets.append(set())
            reasons.append("term_not_found")
            continue

        if len(duis) == 0:
            resolved_sets.append(set())
            reasons.append("term_found_but_no_mapped_descriptor")
            continue

        resolved_sets.append(set(duis))
        reasons.append(None)

    return resolved_sets, reasons

# -------------------------
# Distance computation (unchanged)
# -------------------------
def min_distance_between_dui_sets(
    duis_a: Set[str],
    duis_b: Set[str],
    dui2trees: Dict[str, List[str]],
) -> Optional[int]:
    """
    2つの DescriptorUI 集合に対して
    全ペアの TreeNumber距離を計算し、最小値を返す。
    どちらかが空集合、または全ペアで距離が未定義なら None。
    """
    if not duis_a or not duis_b:
        return None

    best: Optional[int] = None
    for dui_a in duis_a:
        trees_a = dui2trees.get(dui_a, [])
        if not trees_a:
            continue
        for dui_b in duis_b:
            trees_b = dui2trees.get(dui_b, [])
            if not trees_b:
                continue
            d = mesh_tree_distance(trees_a, trees_b)  # 既存の距離（TreeNumber距離）
            if d is None:
                continue
            if best is None or d < best:
                best = d
                if best == 0:
                    return 0
    return best


def _segments(tree_number: str) -> Tuple[str, ...]:
    return tuple(tree_number.split("."))


def _lcp_depth(seg_a: Tuple[str, ...], seg_b: Tuple[str, ...]) -> int:
    m = min(len(seg_a), len(seg_b))
    k = 0
    for i in range(m):
        if seg_a[i] != seg_b[i]:
            break
        k += 1
    return k


def mesh_tree_distance(trees_a: List[str], trees_b: List[str]) -> Optional[int]:
    if not trees_a or not trees_b:
        return None
    segs_a = [(_segments(t), len(_segments(t))) for t in trees_a]
    segs_b = [(_segments(t), len(_segments(t))) for t in trees_b]

    best = None
    for sa, da in segs_a:
        for sb, db in segs_b:
            lcp = _lcp_depth(sa, sb)
            dist = da + db - 2 * lcp
            if best is None or dist < best:
                best = dist
                if best == 0:
                    return 0
    return best


def compute_distance_matrix(
    resolved_dui: List[str],
    dui2trees: Dict[str, List[str]],
    chunk_size: int = 512,
) -> np.ndarray:
    n = len(resolved_dui)
    trees_list = [dui2trees.get(dui, []) for dui in resolved_dui]

    D = np.full((n, n), np.nan, dtype=np.float32)
    np.fill_diagonal(D, 0.0)

    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        for j0 in range(i0, n, chunk_size):
            j1 = min(n, j0 + chunk_size)
            for i in range(i0, i1):
                ta = trees_list[i]
                for j in range(j0, j1):
                    if j < i:
                        continue
                    tb = trees_list[j]
                    d = mesh_tree_distance(ta, tb)
                    if d is None:
                        continue
                    D[i, j] = float(d)
                    D[j, i] = float(d)
    return D


def compute_distance_matrix_from_dui_sets(
    dui_sets: List[Set[str]],
    dui2trees: Dict[str, List[str]],
    chunk_size: int = 512,
) -> np.ndarray:
    """
    各termが複数のDescriptorUIに対応することを許し、
    距離は「全ペアの最小」を採用して距離行列を作る。
    未定義は NaN。
    """
    n = len(dui_sets)
    D = np.full((n, n), np.nan, dtype=np.float32)
    np.fill_diagonal(D, 0.0)

    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        for j0 in range(i0, n, chunk_size):
            j1 = min(n, j0 + chunk_size)

            for i in range(i0, i1):
                A = dui_sets[i]
                for j in range(j0, j1):
                    if j < i:
                        continue
                    B = dui_sets[j]
                    d = min_distance_between_dui_sets(A, B, dui2trees)
                    if d is None:
                        continue
                    D[i, j] = float(d)
                    D[j, i] = float(d)

    return D

def save_csv(path: str, labels: List[str], D: np.ndarray):
    import pandas as pd
    pd.DataFrame(D).to_csv(path, header=False, index=False)
    '''
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for lab, row in zip(labels, D):
            w.writerow([lab] + [("" if np.isnan(x) else f"{x:g}") for x in row])
    '''
    

def save_sparse_npz(path: str, D: np.ndarray):
    from scipy import sparse
    mask = ~np.isnan(D)
    rows, cols = np.where(mask)
    data = D[rows, cols].astype(np.float32)
    S = sparse.csr_matrix((data, (rows, cols)), shape=D.shape)
    sparse.save_npz(path, S)


def write_report(path: str, inputs: List[str], reasons: List[Optional[str]]):
    with open(path, "w", encoding="utf-8") as f:
        f.write("input\tnormalized\treason\n")
        for x, r in zip(inputs, reasons):
            if r is None:
                continue
            f.write(f"{x}\t{normalize_term(x)}\t{r}\n")

# --- Add this block after you have built the dicts:
#     dui2trees, desc_normterm2duis = load_desc_indexes(args.desc)
#     supp_normterm2mapped_duis = load_supp_term_mappings_to_descriptor_ui(args.supp)  (if args.supp)
#     normterm2duis = merge_term_indexes(desc_normterm2duis, supp_normterm2mapped_duis)

import json
from typing import Dict, Set, Optional

def _setdict_to_sortedlist(d: Dict[str, Set[str]]) -> Dict[str, list]:
    # JSONに書ける形へ（Set -> sorted list）
    return {k: sorted(v) for k, v in d.items()}

def dump_term_indexes(
    desc_normterm2duis: Dict[str, Set[str]],
    supp_normterm2mapped_duis: Optional[Dict[str, Set[str]]],
    normterm2duis: Dict[str, Set[str]],
    out_prefix: str,
):
    """
    3つの辞書をファイルに出力する（中身の確認・デバッグ用）
      - <prefix>.desc_normterm2duis.json
      - <prefix>.supp_normterm2mapped_duis.json   (suppが無い場合は出さない)
      - <prefix>.normterm2duis.json
    """
    # 1) desc
    with open(f"{out_prefix}.desc_normterm2duis.json", "w", encoding="utf-8") as f:
        json.dump(_setdict_to_sortedlist(desc_normterm2duis), f, ensure_ascii=False, indent=2)

    # 2) supp（存在する場合のみ）
    if supp_normterm2mapped_duis is not None:
        with open(f"{out_prefix}.supp_normterm2mapped_duis.json", "w", encoding="utf-8") as f:
            json.dump(_setdict_to_sortedlist(supp_normterm2mapped_duis), f, ensure_ascii=False, indent=2)

    # 3) merged
    with open(f"{out_prefix}.normterm2duis.json", "w", encoding="utf-8") as f:
        json.dump(_setdict_to_sortedlist(normterm2duis), f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(
        description="Build MeSH TreeNumber-based distance matrix from terms; supports desc + supp (SCR) by mapping SCR terms to DescriptorUIs."
    )
    ap.add_argument("--desc", required=True, help="MeSH Descriptor XML path (descYYYY.xml or .xml.gz)")
    ap.add_argument("--supp", default=None, help="Optional MeSH Supplementary Concept XML path (suppYYYY.xml or .xml.gz)")
    ap.add_argument("--terms", required=True, help="Text file: one term per line (preferred/entry terms; may include SCR terms)")
    ap.add_argument("--out_npy", required=True, help="Output .npy path for dense distance matrix (float32, NaN for missing)")
    ap.add_argument("--out_csv", default=None, help="Optional output .csv path")
    ap.add_argument("--out_npz", default=None, help="Optional output .npz path (sparse CSR, NaN dropped)")
    ap.add_argument("--chunk", type=int, default=512, help="Block size for pairwise computation (default: 512)")
    ap.add_argument("--policy", choices=["unique_only", "first"], default="unique_only",
                    help="Resolve ambiguous term mapping to multiple DescriptorUIs: unique_only=drop, first=pick one.")
    ap.add_argument("--report", default="missing.tsv", help="Report path for unresolved/ambiguous terms (default: missing.tsv)")
    args = ap.parse_args()

    terms = read_lines(args.terms)
    if not terms:
        print("No terms provided.", file=sys.stderr)
        sys.exit(1)

    dui2trees, desc_normterm2duis = load_desc_indexes(args.desc)

    supp_normterm2mapped_duis = None
    if args.supp:
        supp_normterm2mapped_duis = load_supp_term_mappings_to_descriptor_ui(args.supp)

    normterm2duis = merge_term_indexes(desc_normterm2duis, supp_normterm2mapped_duis)
    '''
    dump_term_indexes(
        desc_normterm2duis=desc_normterm2duis,
        supp_normterm2mapped_duis=supp_normterm2mapped_duis,
        normterm2duis=normterm2duis,
        out_prefix="mesh_index_dump"
    )
    '''
    #resolved_dui, reasons = resolve_terms_to_descriptor_ui(terms, normterm2duis, policy=args.policy)
    resolved_dui_sets, reasons = resolve_terms_to_descriptor_ui_sets(terms, normterm2duis)
    
    # Summary
    not_found = sum(1 for r in reasons if r == "term_not_found")
    no_mapped = sum(1 for r in reasons if r == "term_found_but_no_mapped_descriptor")
    ambiguous = sum(1 for r in reasons if r and r.startswith("ambiguous_multiple_dui"))
    #no_tree = sum(1 for dui, r in zip(resolved_dui, reasons) if r is None and dui not in dui2trees)

    print(
        f"[INFO] n_terms={len(terms)} not_found={not_found} no_mapped_descriptor={no_mapped} "
        #f"ambiguous={ambiguous} resolved_but_no_tree={no_tree}",
        ,
        file=sys.stderr
    )

    if args.report:
        write_report(args.report, terms, reasons)
        print(f"[INFO] wrote report: {args.report}", file=sys.stderr)

    #D = compute_distance_matrix(resolved_dui, dui2trees, chunk_size=args.chunk)
    D = compute_distance_matrix_from_dui_sets(resolved_dui_sets, dui2trees, chunk_size=args.chunk)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npy)), exist_ok=True)
    np.save(args.out_npy, D)
    print(f"[INFO] saved dense matrix: {args.out_npy} shape={D.shape}", file=sys.stderr)

    if args.out_csv:
        save_csv(args.out_csv, terms, D)
        print(f"[INFO] saved CSV: {args.out_csv}", file=sys.stderr)

    if args.out_npz:
        save_sparse_npz(args.out_npz, D)
        print(f"[INFO] saved sparse NPZ: {args.out_npz}", file=sys.stderr)

if __name__ == "__main__":
    main()
