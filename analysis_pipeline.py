#!/usr/bin/env python3
"""
================================================================
SECRETOME REMODELING UNDER HYPERGLYCEMIA
GSE144605 + GSE178121 — Complete Analysis Pipeline
================================================================
Author  : Jonathan Ribot
Date    : 2026
Paper   : "Hyperglycemia does not induce a uniform stromal response:
           computational dissection of the secretome program in
           adipose stromal cells versus retinal pericytes"
================================================================
"""

import os, gzip, urllib.request, json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, special, optimize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)

for d in ["data_raw","data_processed","results/tables","results/figures"]:
    os.makedirs(d, exist_ok=True)

# ================================================================
# 1. STATISTICAL FUNCTIONS — Limma eBayes in Python
#    Based on Smyth (2004) Statistical Applications in Genetics
#    and Molecular Biology 3(1), Article 3.
# ================================================================

def fit_limma(Y, X):
    """Ordinary least squares fit for each gene (row of Y)."""
    n, p = X.shape
    df_resid = n - p
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = (XtX_inv @ X.T @ Y.T).T          # (genes x groups)
    resid = Y - (X @ beta.T).T
    sigma2 = np.sum(resid**2, axis=1) / df_resid
    return beta, sigma2, df_resid, XtX_inv

def ebayes(sigma2, df_resid):
    """Empirical Bayes moderation of gene-wise variances (Smyth 2004)."""
    log_s2 = np.log(sigma2 + 1e-10)
    var_log = np.var(log_s2)
    mean_log = np.mean(log_s2)
    def obj(d0):
        if d0 <= 0: return 1e10
        return abs(special.polygamma(1, d0/2) - var_log)
    res = optimize.minimize_scalar(obj, bounds=(0.1, 100), method='bounded')
    d0 = max(res.x, 0.5)
    s0_2 = max(np.exp(mean_log - special.digamma(d0/2) + np.log(d0/2)), 1e-6)
    s2_post = (d0 * s0_2 + df_resid * sigma2) / (d0 + df_resid)
    df_total = d0 + df_resid
    print(f"  eBayes: d0={d0:.2f}, s0^2={s0_2:.5f}, df_total={df_total:.2f}")
    return s2_post, df_total, d0, s0_2

def compute_contrasts(beta, cov_coef, C):
    """Compute contrast estimates and their variances."""
    return beta @ C, np.diag(C.T @ cov_coef @ C)

def moderated_ttest(beta_c, var_c, s2_post, df_total):
    """Moderated t-statistics using posterior variance."""
    se = np.sqrt(np.outer(s2_post, var_c))
    t = beta_c / se
    p = 2 * stats.t.sf(np.abs(t), df=df_total)
    return t, p

def bh_adjust(pvals):
    """Benjamini-Hochberg FDR correction."""
    n = len(pvals)
    idx = np.argsort(pvals)
    adj = np.zeros(n)
    adj[idx[-1]] = pvals[idx[-1]]
    for i in range(n-2, -1, -1):
        adj[idx[i]] = min(adj[idx[i+1]], pvals[idx[i]] * n / (i+1))
    return np.clip(adj, 0, 1)


# ================================================================
# 2. DATA DOWNLOAD & PARSING
# ================================================================

GEO_URL  = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/"
            "GSE144605/matrix/GSE144605_series_matrix.txt.gz")
GEO_FILE = "data_raw/GSE144605_series_matrix.txt.gz"

# GPL annotation for Clariom S Human
GPL_URL  = ("https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL28nnn/"
            "GPL28102/annot/GPL28102.annot.gz")
GPL_FILE = "data_raw/GPL28102_annotation.txt.gz"


def download_file(url, dest):
    if not os.path.exists(dest):
        print(f"  Downloading {os.path.basename(dest)}...")
        urllib.request.urlretrieve(url, dest)
        print(f"  Done: {os.path.getsize(dest)/1e6:.1f} MB")


def load_gpl_annotation():
    """Load GPL28102 annotation to map probe IDs → gene symbols."""
    download_file(GPL_URL, GPL_FILE)
    print("  Parsing GPL28102 annotation...")
    
    # Read the annotation file, skipping comment lines
    rows = []
    header = None
    with gzip.open(GPL_FILE, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("#") or line.startswith("!"):
                continue
            parts = line.strip().split("\t")
            if header is None:
                header = parts
                continue
            rows.append(parts)
    
    annot = pd.DataFrame(rows, columns=header[:len(rows[0])] if rows else header)
    print(f"  GPL annotation: {len(annot)} probes, columns: {list(annot.columns[:8])}")
    
    # Find the ID and gene symbol columns
    id_col = None
    sym_col = None
    for c in annot.columns:
        cu = c.upper().strip()
        if cu in ["ID", "PROBE_ID", "PROBEID", "PROBE SET ID"]:
            id_col = c
        if "gene symbol" in c.lower() or cu == "GENE_SYMBOL" or cu == "SYMBOL":
            sym_col = c
        if "gene assignment" in c.lower():
            gene_assign_col = c
    
    if id_col is None:
        id_col = annot.columns[0]
    
    # If no direct symbol column, try to extract from "Gene assignment"
    if sym_col is None and 'gene_assign_col' in dir():
        print("  Extracting symbols from Gene Assignment column...")
        def extract_symbol(val):
            if pd.isna(val) or val == "---" or not val:
                return ""
            # Gene assignment format: "NM_xxx // SYMBOL // description // ..."
            parts = str(val).split("//")
            if len(parts) >= 2:
                sym = parts[1].strip()
                if sym and sym != "---":
                    return sym
            return ""
        annot["_symbol"] = annot[gene_assign_col].apply(extract_symbol)
        sym_col = "_symbol"
    
    if sym_col is None:
        print("  WARNING: No gene symbol column found in annotation!")
        print(f"  Available columns: {list(annot.columns)}")
        return {}
    
    # Build probe → symbol mapping
    mapping = {}
    for _, row in annot.iterrows():
        pid = str(row[id_col]).strip()
        sym = str(row[sym_col]).strip()
        if sym and sym not in ["", "nan", "---", "NA"]:
            mapping[pid] = sym
    
    print(f"  Annotation mapped: {len(mapping)} probes → gene symbols")
    # Show some examples
    examples = list(mapping.items())[:5]
    for pid, sym in examples:
        print(f"    {pid} → {sym}")
    
    return mapping


def parse_gse144605():
    """Parse the GEO series matrix file for GSE144605."""
    print("Parsing GSE144605...")
    download_file(GEO_URL, GEO_FILE)
    
    with gzip.open(GEO_FILE, "rt") as f:
        lines = f.readlines()
    
    meta = {}
    char_lines = []
    in_table, header, rows = False, None, []
    
    for line in lines:
        if line.startswith("!Sample_geo_accession"):
            meta["sample_id"] = [x.strip().strip('"') for x in line.strip().split("\t")[1:]]
        elif line.startswith("!Sample_title"):
            meta["title"] = [x.strip().strip('"') for x in line.strip().split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            char_lines.append([x.strip().strip('"') for x in line.strip().split("\t")[1:]])
        elif line.startswith("!series_matrix_table_begin"):
            in_table = True
            continue
        elif line.startswith("!series_matrix_table_end"):
            break
        elif in_table:
            parts = line.strip().split("\t")
            if header is None:
                header = [x.strip().strip('"') for x in parts]
            else:
                probe = parts[0].strip('"')
                vals = []
                for x in parts[1:]:
                    x = x.strip()
                    try:
                        vals.append(float(x))
                    except ValueError:
                        vals.append(np.nan)
                rows.append([probe] + vals)
    
    # Parse characteristics lines
    for char_line in char_lines:
        key_val = [x.split(":", 1) for x in char_line]
        if len(key_val[0]) == 2:
            key = key_val[0][0].strip().lower()
            vals = [x[1].strip() if len(x) > 1 else "" for x in key_val]
            if "cell type" in key or "cell_type" in key:
                meta["cell_type"] = vals
            elif "treatment" in key or "glucose" in key or "condition" in key:
                meta["glucose"] = vals
    
    df_meta = pd.DataFrame(meta)
    print(f"  Samples: {len(df_meta)}")
    print(f"  Raw metadata:")
    print(df_meta[["sample_id", "title"]].to_string(index=False))
    
    if "cell_type" in df_meta.columns:
        print(f"\n  Cell types: {df_meta['cell_type'].unique()}")
    if "glucose" in df_meta.columns:
        print(f"  Glucose conditions: {df_meta['glucose'].unique()}")
    
    # Map cell types and conditions
    ct_map = {
        "human retinal microvascular pericyte": "HRMVPC",
        "retinal pericyte": "HRMVPC",
        "pericyte": "HRMVPC",
        "hrmvpc": "HRMVPC",
        "adipose stromal cell": "ASC",
        "adipose-derived stromal cell": "ASC",
        "asc": "ASC",
        "adipose stem cell": "ASC",
    }
    gl_map = {
        "high glucose": "HG", "high_glucose": "HG", "hg": "HG",
        "normal glucose": "NG", "normal_glucose": "NG", "ng": "NG",
        "4.5 g/l": "HG", "1 g/l": "NG",
    }
    
    def map_val(val, mapping):
        val_low = str(val).lower().strip()
        for k, v in mapping.items():
            if k in val_low:
                return v
        return val_low.upper()
    
    if "cell_type" not in df_meta.columns:
        # Try to infer from title
        df_meta["cell_type"] = df_meta["title"].apply(
            lambda x: "HRMVPC" if any(k in x.lower() for k in ["pericyte","hrmvp","retinal"]) 
            else "ASC" if any(k in x.lower() for k in ["adipose","asc"]) else "UNKNOWN")
    else:
        df_meta["cell_type_short"] = df_meta["cell_type"].apply(lambda x: map_val(x, ct_map))
    
    if "glucose" not in df_meta.columns:
        df_meta["glucose"] = df_meta["title"].apply(
            lambda x: "HG" if any(k in x.lower() for k in ["high","hg","4.5"]) 
            else "NG" if any(k in x.lower() for k in ["normal","ng","1 g"]) else "UNKNOWN")
    else:
        df_meta["glucose_short"] = df_meta["glucose"].apply(lambda x: map_val(x, gl_map))
    
    ct_col = "cell_type_short" if "cell_type_short" in df_meta.columns else "cell_type"
    gl_col = "glucose_short" if "glucose_short" in df_meta.columns else "glucose"
    
    df_meta["group"] = (df_meta[ct_col] + "_" + df_meta[gl_col]).str.upper()
    
    print(f"\n  Group assignment:")
    print(df_meta[["sample_id", "group"]].to_string(index=False))
    print(f"\n  Group counts: {dict(df_meta['group'].value_counts())}")
    
    # Build expression matrix
    expr = pd.DataFrame(rows, columns=header).set_index(header[0])
    expr.index.name = "probe_id"
    # Remove control probes
    expr = expr[~expr.index.str.startswith("AFFX")]
    print(f"  Expression matrix: {expr.shape[0]} probes x {expr.shape[1]} samples")
    
    # Save
    df_meta.to_csv("data_processed/metadata.csv", index=False)
    expr.to_csv("data_processed/expression_matrix.csv")
    
    return expr, df_meta


# ================================================================
# 3. SECRETOME GENE PANEL — 80+ genes in 12 functional categories
# ================================================================

GENE_SYMBOLS_OF_INTEREST = [
    "IL6","IL1B","TNF","IL10","IL11","CCL2","CCL5","CXCL1","CXCL12","CXCL10",
    "VEGFA","VEGFB","VEGFC","ANGPT1","ANGPT2","ANGPTL4","FLT1","IGF1","FGF2","FGF7",
    "PDGFA","PDGFB","PDGFC","HGF","BDNF","TGFB1","TGFB2","THBS1","THBS2","SERPINF1",
    "MMP2","MMP9","MMP14","TIMP1","TIMP2","TIMP3","COL1A1","COL3A1","COL4A1","FN1",
    "ICAM1","VCAM1","SPP1","PLAU","VWF","SLC2A1","HK1","HK2","PKM",
    "INSR","IRS1","IRS2","NFE2L2","SOD2","CAT","HMOX1","HIF1A","PTGS2","SERPINE1","FAS",
]

PATHWAYS = {
    "Pro-inflammatory cytokines": ["IL6","IL1B","TNF","IL11"],
    "Anti-inflammatory":          ["IL10","TGFB1","TGFB2"],
    "Chemokines":                 ["CCL2","CCL5","CXCL1","CXCL10","CXCL12"],
    "Angiogenic factors":         ["VEGFA","VEGFB","VEGFC","ANGPT1","ANGPT2","ANGPTL4","FLT1","HGF","IGF1"],
    "Growth factors":             ["FGF2","FGF7","PDGFA","PDGFB","PDGFC","BDNF"],
    "ECM remodeling":             ["MMP2","MMP9","MMP14","TIMP1","TIMP2","TIMP3","PLAU","SERPINE1"],
    "Collagens / Laminins":       ["COL1A1","COL3A1","COL4A1","FN1"],
    "Anti-angiogenic":            ["THBS1","THBS2","SERPINF1","FAS"],
    "Adhesion molecules":         ["ICAM1","VCAM1","SPP1","VWF"],
    "Glycolysis":                 ["SLC2A1","HK1","HK2","PKM"],
    "Insulin signaling":          ["INSR","IRS1","IRS2"],
    "Oxidative stress":           ["NFE2L2","SOD2","CAT","HMOX1","HIF1A","PTGS2"],
}

ORTHOLOGS = {
    "IL6":"Il6","IL1B":"Il1b","TNF":"Tnf","IL10":"Il10","TGFB1":"Tgfb1","TGFB2":"Tgfb2",
    "CCL2":"Ccl2","CCL5":"Ccl5","CXCL1":"Cxcl1","CXCL10":"Cxcl10","CXCL12":"Cxcl12",
    "VEGFA":"Vegfa","VEGFB":"Vegfb","VEGFC":"Vegfc","ANGPT1":"Angpt1","ANGPT2":"Angpt2",
    "ANGPTL4":"Angptl4","FLT1":"Flt1","IGF1":"Igf1","FGF2":"Fgf2","PDGFA":"Pdgfa",
    "PDGFB":"Pdgfb","HGF":"Hgf","BDNF":"Bdnf","MMP2":"Mmp2","MMP9":"Mmp9","MMP14":"Mmp14",
    "TIMP1":"Timp1","TIMP2":"Timp2","TIMP3":"Timp3","COL1A1":"Col1a1","COL3A1":"Col3a1",
    "FN1":"Fn1","ICAM1":"Icam1","VCAM1":"Vcam1","SPP1":"Spp1","PLAU":"Plau","VWF":"Vwf",
    "SLC2A1":"Slc2a1","HK2":"Hk2","PKM":"Pkm","INSR":"Insr","NFE2L2":"Nfe2l2",
    "SOD2":"Sod2","CAT":"Cat","HMOX1":"Hmox1","HIF1A":"Hif1a","PTGS2":"Ptgs2",
    "SERPINE1":"Serpine1","THBS1":"Thbs1","THBS2":"Thbs2",
    "PDGFC":"Pdgfc","COL4A1":"Col4a1","FAS":"Fas",
}


# ================================================================
# 4. MAIN DIFFERENTIAL EXPRESSION ANALYSIS
# ================================================================

def run_analysis():
    """Run limma-eBayes differential expression on GSE144605."""
    expr = pd.read_csv("data_processed/expression_matrix.csv", index_col=0)
    meta = pd.read_csv("data_processed/metadata.csv")
    
    group_levels = sorted(meta["group"].unique())
    print(f"  Groups: {group_levels}")
    
    # Ensure we have the 4 expected groups
    expected = {"ASC_NG","ASC_HG","HRMVPC_NG","HRMVPC_HG"}
    if not expected.issubset(set(group_levels)):
        print(f"  WARNING: Expected {expected}, got {set(group_levels)}")
        # Try to proceed anyway
    
    group_levels = ["ASC_NG","ASC_HG","HRMVPC_NG","HRMVPC_HG"]
    samples = list(meta["sample_id"])
    
    Y = expr[samples].values.astype(float)
    gene_ids = list(expr.index)
    
    # Design matrix
    X = np.zeros((len(samples), 4))
    for i, sid in enumerate(samples):
        grp = meta[meta["sample_id"]==sid]["group"].values[0]
        if grp in group_levels:
            X[i, group_levels.index(grp)] = 1
        else:
            print(f"  WARNING: Sample {sid} has unknown group {grp}")
    
    print(f"  Fitting linear model: {Y.shape[0]} genes x {Y.shape[1]} samples...")
    beta, sigma2, df_resid, cov = fit_limma(Y, X)
    s2_post, df_total, d0, s0_2 = ebayes(sigma2, df_resid)
    
    # Contrast matrix:
    # [ASC_HG vs ASC_NG, HRMVPC_HG vs HRMVPC_NG, HRMVPC vs ASC (NG), HRMVPC vs ASC (HG)]
    C = np.array([[-1, 1, 0, 0],
                  [ 0, 0,-1, 1],
                  [-1, 0, 1, 0],
                  [ 0,-1, 0, 1]], dtype=float).T
    cnames = ["ASC_HG_vs_NG","HRMVPC_HG_vs_NG","HRMVPC_vs_ASC_NG","HRMVPC_vs_ASC_HG"]
    
    beta_c, var_c = compute_contrasts(beta, cov, C)
    t_stat, p_vals = moderated_ttest(beta_c, var_c, s2_post, df_total)
    
    # Load probe annotation
    print("  Loading probe annotation...")
    probe_to_symbol = load_gpl_annotation()
    
    results = {}
    for ci, cname in enumerate(cnames):
        logFC = beta_c[:, ci]
        pval = p_vals[:, ci]
        fdr = bh_adjust(pval)
        
        df = pd.DataFrame({
            "probe_id": gene_ids,
            "logFC": logFC,
            "t_stat": t_stat[:, ci],
            "pval": pval,
            "fdr": fdr,
        })
        df["symbol"] = df["probe_id"].map(probe_to_symbol)
        
        df.to_csv(f"results/tables/limma_{cname}_all.csv", index=False)
        
        n_fdr = (fdr < 0.05).sum()
        n_fc = ((fdr < 0.05) & (np.abs(logFC) > 1)).sum()
        n_nom = ((pval < 0.01) & (np.abs(logFC) > 0.5)).sum()
        n_ann = df["symbol"].notna().sum()
        sec_found = df[df["symbol"].isin(GENE_SYMBOLS_OF_INTEREST)]["symbol"].nunique()
        
        print(f"  {cname}: FDR<0.05={n_fdr}, |FC|>1&FDR<0.05={n_fc}, "
              f"nominal={n_nom}, annotated={n_ann}, secretome_panel={sec_found}")
        
        results[cname] = df
    
    return results, meta, expr, samples, probe_to_symbol


# ================================================================
# 5. PATHWAY ANALYSIS
# ================================================================

def run_pathways(results):
    """Pathway-level analysis using mean moderated t-statistics."""
    res_asc  = results["ASC_HG_vs_NG"]
    res_peri = results["HRMVPC_HG_vs_NG"]
    
    def best_per_gene(df):
        df2 = df[df["symbol"].notna() & (df["symbol"] != "nan") & (df["symbol"] != "")].copy()
        if len(df2) == 0:
            return pd.DataFrame(columns=["t_stat","logFC","pval","fdr"])
        df2["abs_t"] = df2["t_stat"].abs()
        return df2.sort_values("abs_t", ascending=False).drop_duplicates("symbol").set_index("symbol")
    
    asc_g  = best_per_gene(res_asc)
    peri_g = best_per_gene(res_peri)
    
    print(f"  Unique annotated genes — ASC: {len(asc_g)}, HRMVPC: {len(peri_g)}")
    print(f"  Secretome panel genes found in ASC: {len(asc_g.index.intersection(GENE_SYMBOLS_OF_INTEREST))}")
    print(f"  Secretome panel genes found in HRMVPC: {len(peri_g.index.intersection(GENE_SYMBOLS_OF_INTEREST))}")
    
    rows = []
    for pw, genes in PATHWAYS.items():
        for ct_name, gdf in [("ASC", asc_g), ("HRMVPC", peri_g)]:
            if len(gdf) == 0:
                continue
            present = [g for g in genes if g in gdf.index]
            if len(present) < 2:
                continue
            t_vals = gdf.loc[present, "t_stat"].values
            mean_t = np.mean(t_vals)
            if len(t_vals) > 1:
                _, pval = stats.ttest_1samp(t_vals, 0)
            else:
                pval = 1.0
            rows.append({
                "pathway": pw, "cell_type": ct_name,
                "n": len(present), "mean_t": round(mean_t, 4),
                "pval": round(pval, 6),
                "genes": ",".join(present)
            })
    
    if len(rows) == 0:
        print("  WARNING: No pathway genes matched probes. Check annotation.")
        return pd.DataFrame(), pd.DataFrame()
    
    pw_df = pd.DataFrame(rows)
    pw_df.to_csv("results/tables/pathway_analysis.csv", index=False)
    
    # Concordance between cell types at pathway level
    asc_t  = pw_df[pw_df["cell_type"]=="ASC"].set_index("pathway")["mean_t"]
    peri_t = pw_df[pw_df["cell_type"]=="HRMVPC"].set_index("pathway")["mean_t"]
    common = asc_t.index.intersection(peri_t.index)
    
    if len(common) == 0:
        print("  No common pathways between ASC and HRMVPC")
        return pw_df, pd.DataFrame()
    
    conc = pd.DataFrame({
        "pathway": list(common),
        "mean_t_ASC": asc_t[common].values,
        "mean_t_HRMVPC": peri_t[common].values,
        "concordance": asc_t[common].values * peri_t[common].values,
    })
    conc.to_csv("results/tables/pathway_concordance.csv", index=False)
    
    print("\n  Pathway analysis results:")
    print(pw_df[["pathway","cell_type","n","mean_t","pval"]].to_string(index=False))
    
    n_conc = (conc["concordance"] > 0).sum()
    n_disc = (conc["concordance"] <= 0).sum()
    print(f"\n  Pathway concordance: {n_conc} concordant, {n_disc} discordant out of {len(conc)}")
    
    return pw_df, conc


# ================================================================
# 6. GENE-LEVEL CONCORDANCE ANALYSIS
# ================================================================

def run_concordance(results):
    """Compare glucose effect between ASC and HRMVPC at gene level."""
    res_asc  = results["ASC_HG_vs_NG"]
    res_peri = results["HRMVPC_HG_vs_NG"]
    
    sec_rows = []
    for sym in GENE_SYMBOLS_OF_INTEREST:
        row = {"gene": sym}
        for ct_label, rdf in [("asc", res_asc), ("peri", res_peri)]:
            sub = rdf[rdf["symbol"] == sym]
            if len(sub) > 0:
                best = sub.loc[sub["t_stat"].abs().idxmax()]
                row[f"logFC_{ct_label}"] = best["logFC"]
                row[f"t_stat_{ct_label}"] = best["t_stat"]
                row[f"pval_{ct_label}"] = best["pval"]
                row[f"fdr_{ct_label}"] = best["fdr"]
            else:
                row[f"logFC_{ct_label}"] = np.nan
                row[f"t_stat_{ct_label}"] = np.nan
                row[f"pval_{ct_label}"] = np.nan
                row[f"fdr_{ct_label}"] = np.nan
        sec_rows.append(row)
    
    sec = pd.DataFrame(sec_rows)
    sec_valid = sec.dropna(subset=["logFC_asc", "logFC_peri"])
    
    if len(sec_valid) < 3:
        print(f"  Only {len(sec_valid)} secretome genes matched — insufficient for concordance")
        sec.to_csv("results/tables/secretome_concordance.csv", index=False)
        return sec_valid
    
    sec_valid = sec_valid.copy()
    sec_valid["concordant"] = np.sign(sec_valid["logFC_asc"]) == np.sign(sec_valid["logFC_peri"])
    
    r, p = stats.pearsonr(sec_valid["logFC_asc"], sec_valid["logFC_peri"])
    nc = sec_valid["concordant"].sum()
    nd = (~sec_valid["concordant"]).sum()
    
    print(f"  Secretome concordance: {len(sec_valid)} genes analyzed")
    print(f"  Pearson r = {r:.3f}, p = {p:.4f}")
    print(f"  Concordant = {nc}, Discordant = {nd}, Ratio = {nc/max(nd,1):.1f}:1")
    
    sec_valid.to_csv("results/tables/secretome_concordance.csv", index=False)
    sec.to_csv("results/tables/secretome_panel_full.csv", index=False)
    
    return sec_valid


# ================================================================
# 7. IN VIVO VALIDATION (GSE178121 — STZ mouse retina scRNA-seq)
# ================================================================

MARKERS_MOUSE = {
    "Pericyte":      ["Pdgfrb","Rgs5","Angpt1","Notch3","Cspg4"],
    "Endothelial":   ["Pecam1","Vwf","Flt1","Cdh5"],
    "Muller":        ["Rlbp1","Glul","Sox9"],
    "Bipolar":       ["Vsx2","Pcp2"],
    "Photoreceptor": ["Rho","Opn1sw"],
    "RGC":           ["Rbpms","Sncg"],
    "Microglia":     ["Cx3cr1","Aif1","Tmem119"],
}


def download_gse178121():
    """Download GSE178121 supplementary data."""
    supp_url = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/"
                "GSE178121/suppl/")
    mat_file = "data_raw/GSE178121_count_matrix.csv.gz"
    
    if os.path.exists(mat_file):
        return mat_file
    
    # Try several possible filenames
    possible_files = [
        "GSE178121_count_matrix.csv.gz",
        "GSE178121_raw_counts.csv.gz",
        "GSE178121_expression_matrix.csv.gz",
        "GSE178121_UMI_counts.csv.gz",
    ]
    
    for fname in possible_files:
        url = supp_url + fname
        try:
            print(f"  Trying {url}...")
            urllib.request.urlretrieve(url, mat_file)
            if os.path.getsize(mat_file) > 1000:
                print(f"  Downloaded: {os.path.getsize(mat_file)/1e6:.1f} MB")
                return mat_file
        except Exception:
            continue
    
    # Try to list supplementary files from the series matrix
    series_url = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/"
                  "GSE178121/matrix/GSE178121_series_matrix.txt.gz")
    series_file = "data_raw/GSE178121_series_matrix.txt.gz"
    try:
        download_file(series_url, series_file)
        with gzip.open(series_file, "rt") as f:
            for line in f:
                if "supplementary_file" in line.lower() or "ftp" in line.lower():
                    print(f"  Series info: {line.strip()[:200]}")
    except Exception as e:
        print(f"  Could not fetch series matrix: {e}")
    
    print("  GSE178121 count matrix not found — in vivo validation will be skipped.")
    print("  You can manually download from:")
    print("  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE178121")
    return None


def run_invivo(results):
    """Cross-species validation using GSE178121 mouse retina data."""
    mat_file = download_gse178121()
    
    if mat_file is None or not os.path.exists(mat_file):
        print("  Skipping in vivo validation (data not available)")
        return pd.DataFrame(), pd.DataFrame()
    
    print("  Loading GSE178121...")
    try:
        count = pd.read_csv(mat_file, index_col=0)
    except Exception as e:
        print(f"  Error reading count matrix: {e}")
        return pd.DataFrame(), pd.DataFrame()
    
    print(f"  Count matrix: {count.shape[0]} genes x {count.shape[1]} cells")
    
    # Normalize: CPM → log
    cpm = count.div(count.sum(axis=0), axis=1) * 1e4
    logn = np.log1p(cpm)
    
    # Assign conditions from column names
    conds = []
    for c in count.columns:
        cl = str(c).lower()
        if any(k in cl for k in ["ctrl","control","con","wt","normal"]):
            conds.append("Control")
        elif any(k in cl for k in ["stz","diab","dm","db"]):
            conds.append("STZ")
        else:
            conds.append("Unknown")
    
    meta_sc = pd.DataFrame({"cell_id": count.columns, "condition": conds})
    n_ctrl = (meta_sc["condition"]=="Control").sum()
    n_stz = (meta_sc["condition"]=="STZ").sum()
    print(f"  Conditions: Control={n_ctrl}, STZ={n_stz}, Unknown={(meta_sc['condition']=='Unknown').sum()}")
    
    # Score cell types by marker expression
    scores = {}
    for ct, markers in MARKERS_MOUSE.items():
        present = [m for m in markers if m in logn.index]
        if present:
            scores[ct] = logn.loc[present].mean(axis=0)
    
    if not scores:
        print("  No marker genes found — cannot assign cell types")
        return pd.DataFrame(), pd.DataFrame()
    
    score_df = pd.DataFrame(scores, index=count.columns)
    meta_sc["cell_type"] = score_df.idxmax(axis=1).values
    
    print(f"  Cell type distribution:")
    print(f"  {dict(meta_sc['cell_type'].value_counts())}")
    
    # Select pericytes
    ctrl_peri = meta_sc[(meta_sc["cell_type"]=="Pericyte") & 
                        (meta_sc["condition"]=="Control")]["cell_id"].values
    stz_peri = meta_sc[(meta_sc["cell_type"]=="Pericyte") & 
                       (meta_sc["condition"]=="STZ")]["cell_id"].values
    
    print(f"  Pericytes: {len(ctrl_peri)} Control, {len(stz_peri)} STZ")
    
    if len(ctrl_peri) < 3 or len(stz_peri) < 3:
        print("  Insufficient pericytes for DE analysis")
        return pd.DataFrame(), pd.DataFrame()
    
    # Differential expression on orthologs
    de_rows = []
    for hg, mg in ORTHOLOGS.items():
        if mg not in logn.index:
            continue
        ctrl_e = logn.loc[mg, ctrl_peri].values
        stz_e  = logn.loc[mg, stz_peri].values
        logfc  = np.mean(stz_e) - np.mean(ctrl_e)
        try:
            _, pval = stats.mannwhitneyu(stz_e, ctrl_e, alternative="two-sided")
        except Exception:
            pval = 1.0
        de_rows.append({
            "human": hg, "mouse": mg,
            "logFC_invivo": logfc, "pval_invivo": pval,
            "mean_ctrl": np.mean(ctrl_e), "mean_stz": np.mean(stz_e),
        })
    
    de_df = pd.DataFrame(de_rows).sort_values("pval_invivo")
    de_df["fdr_invivo"] = bh_adjust(de_df["pval_invivo"].values)
    de_df.to_csv("results/tables/GSE178121_pericyte_DE.csv", index=False)
    
    n_sig = (de_df["fdr_invivo"] < 0.05).sum()
    n_nom = (de_df["pval_invivo"] < 0.05).sum()
    print(f"  In vivo DE: {n_sig} FDR<0.05, {n_nom} nominal p<0.05 out of {len(de_df)}")
    print(f"  Top genes:")
    print(de_df.head(10)[["human","logFC_invivo","pval_invivo","fdr_invivo"]].to_string(index=False))
    
    # Cross-species concordance with in vitro HRMVPC results
    res_peri = results["HRMVPC_HG_vs_NG"]
    peri_dict = {}
    for _, row in res_peri[res_peri["symbol"].notna()].iterrows():
        sym = row["symbol"]
        if sym not in peri_dict or abs(row["t_stat"]) > abs(peri_dict[sym]["t_stat"]):
            peri_dict[sym] = row
    
    conc = []
    for _, row in de_df.iterrows():
        if row["human"] in peri_dict:
            conc.append({
                "gene": row["human"],
                "logFC_invitro": peri_dict[row["human"]]["logFC"],
                "logFC_invivo": row["logFC_invivo"],
                "pval_invivo": row["pval_invivo"],
                "fdr_invivo": row["fdr_invivo"],
            })
    
    conc_df = pd.DataFrame(conc)
    if len(conc_df) > 2:
        conc_df["concordant"] = np.sign(conc_df["logFC_invitro"]) == np.sign(conc_df["logFC_invivo"])
        r, p = stats.pearsonr(conc_df["logFC_invitro"], conc_df["logFC_invivo"])
        nc = conc_df["concordant"].sum()
        nd = (~conc_df["concordant"]).sum()
        print(f"\n  Cross-species concordance:")
        print(f"  r = {r:.3f}, p = {p:.3f}")
        print(f"  Concordant = {nc}, Discordant = {nd}, Ratio = {nc/max(nd,1):.1f}:1")
        
        # Highlight FDR-significant in vivo genes
        sig_genes = conc_df[conc_df["fdr_invivo"] < 0.05]
        if len(sig_genes) > 0:
            print(f"  FDR-significant genes: {', '.join(sig_genes['gene'].tolist())}")
            print(f"  All concordant: {sig_genes['concordant'].all()}")
        
        conc_df.to_csv("results/tables/cross_species_concordance.csv", index=False)
    
    return de_df, conc_df


# ================================================================
# 8. FIGURES
# ================================================================

COLORS = {
    "ASC_NG": "#2E86AB", "ASC_HG": "#E84855",
    "HRMVPC_NG": "#3BB273", "HRMVPC_HG": "#F18F01",
}
sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def fig1_pca(expr, meta, samples):
    """PCA of all samples."""
    Y = StandardScaler().fit_transform(expr[samples].values.T)
    pca = PCA(n_components=3)
    coords = pca.fit_transform(Y)
    ve = pca.explained_variance_ratio_ * 100
    groups = [meta[meta["sample_id"]==s]["group"].values[0] for s in samples]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("GSE144605 — PCA | HRMVPC vs ASC × HG vs NG", fontweight="bold", fontsize=13)
    
    for ax, (xi, yi) in zip(axes, [(0,1), (0,2)]):
        for g in COLORS:
            idx = [i for i, gr in enumerate(groups) if gr == g]
            if not idx:
                continue
            mk = "o" if "HRMVPC" in g else "s"
            ax.scatter(coords[idx, xi], coords[idx, yi],
                       c=COLORS[g], marker=mk, s=130, label=g,
                       edgecolors="white", linewidths=0.5, zorder=3)
        ax.set_xlabel(f"PC{xi+1} ({ve[xi]:.1f}%)", fontsize=11)
        ax.set_ylabel(f"PC{yi+1} ({ve[yi]:.1f}%)", fontsize=11)
        ax.legend(fontsize=8, loc="best")
        ax.axhline(0, color="gray", lw=0.5, ls="--", alpha=0.5)
        ax.axvline(0, color="gray", lw=0.5, ls="--", alpha=0.5)
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig1_PCA.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig1_PCA.png")


def fig2_volcanos(results):
    """Volcano plots for all 4 contrasts."""
    titles = {
        "ASC_HG_vs_NG": "ASC: High vs Normal Glucose",
        "HRMVPC_HG_vs_NG": "HRMVPC: High vs Normal Glucose",
        "HRMVPC_vs_ASC_NG": "HRMVPC vs ASC (Normal Glucose)",
        "HRMVPC_vs_ASC_HG": "HRMVPC vs ASC (High Glucose)",
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("GSE144605 — Limma eBayes Moderated t-test", fontweight="bold", fontsize=14)
    
    for ax, (cname, df) in zip(axes.flat, results.items()):
        df = df.copy()
        df["-logp"] = -np.log10(df["pval"].clip(1e-15))
        
        s1 = (df["fdr"] < 0.05) & (df["logFC"].abs() > 1)
        s2 = (df["fdr"] < 0.05) & (df["logFC"].abs() > 0.5) & ~s1
        ns = ~(s1 | s2)
        
        ax.scatter(df.loc[ns, "logFC"], df.loc[ns, "-logp"],
                   c="#cccccc", s=3, alpha=0.3, rasterized=True)
        ax.scatter(df.loc[s2, "logFC"], df.loc[s2, "-logp"],
                   c="#f4a261", s=8, alpha=0.6, rasterized=True, label="FDR<0.05, |FC|>0.5")
        ax.scatter(df.loc[s1, "logFC"], df.loc[s1, "-logp"],
                   c="#e63946", s=14, alpha=0.9, rasterized=True, label="FDR<0.05, |FC|>1")
        
        # Label top significant genes
        sym_mask = df["symbol"].notna() & (df["symbol"] != "") & (df["symbol"] != "nan")
        top = df[sym_mask & s1].nlargest(8, "-logp")
        for _, r in top.iterrows():
            ax.annotate(r["symbol"], (r["logFC"], r["-logp"]),
                        fontsize=6.5, alpha=0.85,
                        arrowprops=dict(arrowstyle="-", lw=0.3, color="gray"))
        
        ax.axvline(1, color="gray", ls=":", lw=0.5)
        ax.axvline(-1, color="gray", ls=":", lw=0.5)
        ax.set_xlabel("log2 Fold Change")
        ax.set_ylabel("-log10(p-value)")
        ax.set_title(titles.get(cname, cname), fontsize=11)
        ax.legend(fontsize=7, loc="upper right")
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig2_Volcanos.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig2_Volcanos.png")


def fig3_concordance(sec):
    """Secretome gene concordance scatter + bar plot."""
    if len(sec) < 3:
        print("  Skipping Fig3 — insufficient data")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Glucose Effect Concordance — ASC vs HRMVPC (Secretome Panel)",
                 fontweight="bold", fontsize=13)
    
    colors = ["#2a9d8f" if c else "#e76f51" for c in sec["concordant"]]
    
    # Scatter
    axes[0].scatter(sec["logFC_asc"], sec["logFC_peri"], c=colors, s=80, alpha=0.85,
                    edgecolors="white", linewidths=0.5, zorder=3)
    for _, row in sec.iterrows():
        axes[0].annotate(row["gene"], (row["logFC_asc"], row["logFC_peri"]),
                         fontsize=6.5, alpha=0.75)
    r, p = stats.pearsonr(sec["logFC_asc"], sec["logFC_peri"])
    axes[0].set_title(f"logFC scatter — r = {r:.3f}, p = {p:.2e}", fontsize=11)
    axes[0].set_xlabel("logFC ASC (HG vs NG)")
    axes[0].set_ylabel("logFC HRMVPC (HG vs NG)")
    axes[0].axhline(0, color="gray", lw=0.5)
    axes[0].axvline(0, color="gray", lw=0.5)
    # Diagonal
    lims = [min(axes[0].get_xlim()[0], axes[0].get_ylim()[0]),
            max(axes[0].get_xlim()[1], axes[0].get_ylim()[1])]
    axes[0].plot(lims, lims, "k--", lw=0.5, alpha=0.3)
    
    # Bar plot (top 30 by max absolute FC)
    sec_sorted = sec.copy()
    sec_sorted["max_abs_fc"] = sec_sorted[["logFC_asc","logFC_peri"]].abs().max(axis=1)
    sec_sorted = sec_sorted.nlargest(min(30, len(sec_sorted)), "max_abs_fc")
    
    x = np.arange(len(sec_sorted))
    axes[1].bar(x - 0.2, sec_sorted["logFC_asc"], 0.4, color="#f4a261", alpha=0.85, label="ASC")
    axes[1].bar(x + 0.2, sec_sorted["logFC_peri"], 0.4, color="#e63946", alpha=0.85, label="HRMVPC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sec_sorted["gene"], rotation=90, fontsize=7)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].legend(fontsize=9)
    axes[1].set_title("Secretome gene glucose response", fontsize=11)
    axes[1].set_ylabel("log2 Fold Change")
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig3_Concordance.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig3_Concordance.png")


def fig4_pathways(pw_df, conc):
    """Pathway-level heatmap + concordance bar."""
    if len(pw_df) == 0:
        print("  Skipping Fig4 — no pathway data")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle("Pathway-Level Glucose Response Analysis", fontweight="bold", fontsize=13)
    
    # Heatmap
    piv = pw_df.pivot(index="pathway", columns="cell_type", values="mean_t")
    pvpiv = pw_df.pivot(index="pathway", columns="cell_type", values="pval")
    
    # Add significance stars
    annot_matrix = piv.copy().astype(str)
    for pw in piv.index:
        for ct in piv.columns:
            val = piv.loc[pw, ct]
            try:
                p = pvpiv.loc[pw, ct]
                star = " ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else ""
            except Exception:
                star = ""
            annot_matrix.loc[pw, ct] = f"{val:.2f}{star}"
    
    sns.heatmap(piv, annot=annot_matrix, fmt="", center=0, cmap="RdBu_r",
                linewidths=0.5, ax=axes[0], cbar_kws={"label": "Mean moderated t"})
    axes[0].set_title("Mean moderated t-stat per pathway\n(* p<0.05, ** p<0.01, *** p<0.001)",
                      fontsize=10)
    axes[0].set_ylabel("")
    
    # Concordance bars
    if len(conc) > 0:
        bar_c = ["#2a9d8f" if v > 0 else "#e76f51" for v in conc["concordance"]]
        axes[1].barh(conc["pathway"], conc["concordance"], color=bar_c, alpha=0.85)
        axes[1].axvline(0, color="black", lw=1)
        axes[1].set_title("ASC–HRMVPC pathway concordance\n(positive = same direction)", fontsize=10)
        axes[1].set_xlabel("Concordance (product of mean t)")
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig4_Pathways.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig4_Pathways.png")


def fig5_heatmap(expr, meta, samples, probe_to_symbol):
    """Secretome gene expression heatmap."""
    # Find probes matching secretome genes
    symbol_to_probes = {}
    for pid, sym in probe_to_symbol.items():
        if sym in GENE_SYMBOLS_OF_INTEREST and pid in expr.index:
            if sym not in symbol_to_probes:
                symbol_to_probes[sym] = []
            symbol_to_probes[sym].append(pid)
    
    # Take probe with highest variance per gene
    selected_probes = {}
    for sym, probes in symbol_to_probes.items():
        if len(probes) == 1:
            selected_probes[sym] = probes[0]
        else:
            vars_ = expr.loc[probes, samples].var(axis=1)
            selected_probes[sym] = vars_.idxmax()
    
    if len(selected_probes) < 5:
        print(f"  Only {len(selected_probes)} secretome genes found — using top variable probes instead")
        var_probes = expr[samples].var(axis=1).nlargest(50)
        sub = expr.loc[var_probes.index, samples].astype(float)
        sub.index = [probe_to_symbol.get(p, p)[:15] for p in sub.index]
        title = "Top 50 Variable Probes"
    else:
        probe_list = list(selected_probes.values())
        gene_list = list(selected_probes.keys())
        sub = expr.loc[probe_list, samples].astype(float)
        sub.index = gene_list
        title = f"Secretome Panel ({len(gene_list)} genes)"
    
    # Z-score
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).clip(1e-6), axis=0)
    
    # Column annotation
    col_colors = [COLORS.get(meta[meta["sample_id"]==s]["group"].values[0], "#999999") for s in samples]
    
    fig, ax = plt.subplots(figsize=(12, max(8, len(z) * 0.22)))
    sns.heatmap(z, cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5,
                ax=ax, linewidths=0.1, linecolor="lightgray",
                yticklabels=True, xticklabels=True,
                cbar_kws={"label": "Z-score"})
    ax.set_title(f"{title} — Expression Heatmap (Z-score)", fontweight="bold", fontsize=12)
    ax.set_xlabel("")
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig5_SecretomeHeatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig5_SecretomeHeatmap.png")


def fig6_threecol_heatmap(results, probe_to_symbol):
    """Three-column heatmap: ASC response | HRMVPC response | concordance."""
    res_asc = results["ASC_HG_vs_NG"]
    res_peri = results["HRMVPC_HG_vs_NG"]
    
    rows = []
    for sym in GENE_SYMBOLS_OF_INTEREST:
        row = {"gene": sym}
        for ct_label, rdf in [("ASC", res_asc), ("HRMVPC", res_peri)]:
            sub = rdf[rdf["symbol"] == sym]
            if len(sub) > 0:
                best = sub.loc[sub["t_stat"].abs().idxmax()]
                row[f"logFC_{ct_label}"] = best["logFC"]
                row[f"t_{ct_label}"] = best["t_stat"]
            else:
                row[f"logFC_{ct_label}"] = np.nan
                row[f"t_{ct_label}"] = np.nan
        rows.append(row)
    
    df = pd.DataFrame(rows).dropna(subset=["logFC_ASC", "logFC_HRMVPC"])
    if len(df) < 3:
        print("  Skipping Fig6 — insufficient data")
        return
    
    df = df.set_index("gene")
    
    # Sort by pathway membership
    ordered_genes = []
    for pw, genes in PATHWAYS.items():
        for g in genes:
            if g in df.index and g not in ordered_genes:
                ordered_genes.append(g)
    # Add any remaining
    for g in df.index:
        if g not in ordered_genes:
            ordered_genes.append(g)
    df = df.loc[[g for g in ordered_genes if g in df.index]]
    
    fig, axes = plt.subplots(1, 3, figsize=(10, max(8, len(df)*0.25)),
                             gridspec_kw={"width_ratios": [1, 1, 0.5]})
    fig.suptitle("Secretome Panel — Glucose Response by Cell Type",
                 fontweight="bold", fontsize=13)
    
    vmax = max(abs(df["t_ASC"].max()), abs(df["t_HRMVPC"].max()), 3)
    
    sns.heatmap(df[["t_ASC"]].rename(columns={"t_ASC":"ASC"}),
                cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
                ax=axes[0], yticklabels=True, annot=True, fmt=".1f",
                cbar=False, linewidths=0.3)
    axes[0].set_title("ASC\nt-statistic", fontsize=10)
    
    sns.heatmap(df[["t_HRMVPC"]].rename(columns={"t_HRMVPC":"HRMVPC"}),
                cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
                ax=axes[1], yticklabels=False, annot=True, fmt=".1f",
                cbar=True, linewidths=0.3,
                cbar_kws={"label": "Moderated t"})
    axes[1].set_title("HRMVPC\nt-statistic", fontsize=10)
    
    # Concordance column
    conc_vals = (df["t_ASC"] * df["t_HRMVPC"]).to_frame("conc")
    conc_colors = conc_vals.applymap(lambda x: 1 if x > 0 else -1 if x < 0 else 0)
    sns.heatmap(conc_colors, cmap=["#e76f51","#f0f0f0","#2a9d8f"],
                ax=axes[2], yticklabels=False, annot=False, cbar=False,
                linewidths=0.3)
    axes[2].set_title("Conc.", fontsize=10)
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig6_ThreeColumnHeatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig6_ThreeColumnHeatmap.png")


def fig7_invivo(de_df, conc_df):
    """In vivo validation figures."""
    if len(de_df) == 0:
        print("  Skipping Fig7 — no in vivo data")
        return
    
    ncols = 3 if len(conc_df) > 2 else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6*ncols, 6))
    if ncols == 2:
        axes = list(axes) + [None]
    fig.suptitle("GSE178121 × GSE144605 — Cross-Species Validation",
                 fontweight="bold", fontsize=13)
    
    # Panel A: cross-species scatter
    if len(conc_df) > 2 and "concordant" in conc_df.columns:
        colors = ["#2a9d8f" if c else "#e76f51" for c in conc_df["concordant"]]
        axes[0].scatter(conc_df["logFC_invitro"], conc_df["logFC_invivo"],
                        c=colors, s=70, edgecolors="white", linewidths=0.5, zorder=3)
        for _, row in conc_df.iterrows():
            axes[0].annotate(row["gene"], (row["logFC_invitro"], row["logFC_invivo"]),
                             fontsize=6.5, alpha=0.75)
        r, p = stats.pearsonr(conc_df["logFC_invitro"], conc_df["logFC_invivo"])
        axes[0].set_title(f"In vitro vs In vivo — r = {r:.3f}, p = {p:.3f}", fontsize=10)
        axes[0].set_xlabel("logFC HRMVPC in vitro (HG vs NG)")
        axes[0].set_ylabel("logFC pericytes in vivo (STZ vs Ctrl)")
        axes[0].axhline(0, color="gray", lw=0.5)
        axes[0].axvline(0, color="gray", lw=0.5)
    
    # Panel B: top in vivo DEGs
    top = de_df.nsmallest(20, "pval_invivo")
    bc = ["#e63946" if f > 0 else "#457b9d" for f in top["logFC_invivo"]]
    axes[1].barh(range(len(top)), top["logFC_invivo"], color=bc, alpha=0.85)
    axes[1].set_yticks(range(len(top)))
    axes[1].set_yticklabels(top["human"], fontsize=8)
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_title("Top 20 in vivo pericyte DEGs\n(STZ vs Control)", fontsize=10)
    axes[1].set_xlabel("logFC in vivo")
    axes[1].invert_yaxis()
    
    # Panel C: gene-by-gene comparison
    if axes[2] is not None and len(conc_df) > 0:
        conc_sorted = conc_df.sort_values("logFC_invivo")
        y = np.arange(len(conc_sorted))
        axes[2].barh(y - 0.2, conc_sorted["logFC_invitro"], 0.4,
                     color="#f4a261", alpha=0.85, label="In vitro (HRMVPC)")
        axes[2].barh(y + 0.2, conc_sorted["logFC_invivo"], 0.4,
                     color="#2a9d8f", alpha=0.85, label="In vivo (STZ)")
        axes[2].set_yticks(y)
        axes[2].set_yticklabels(conc_sorted["gene"], fontsize=7)
        axes[2].axvline(0, color="black", lw=1)
        axes[2].legend(fontsize=8)
        axes[2].set_title("Gene-by-gene in vitro / in vivo", fontsize=10)
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig7_InVivo.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig7_InVivo.png")


def fig8_sample_distances(expr, meta, samples):
    """Sample distance heatmap."""
    Y = expr[samples].values.astype(float).T
    dist_mat = np.sqrt(np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=2))
    
    groups = [meta[meta["sample_id"]==s]["group"].values[0] for s in samples]
    col_colors = [COLORS.get(g, "#999999") for g in groups]
    
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(dist_mat, xticklabels=samples, yticklabels=samples,
                cmap="YlOrRd_r", ax=ax, linewidths=0.3,
                cbar_kws={"label": "Euclidean distance"})
    ax.set_title("Sample Distance Matrix", fontweight="bold", fontsize=12)
    
    plt.tight_layout()
    plt.savefig("results/figures/Fig8_SampleDistances.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Fig8_SampleDistances.png")


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("RIBOT 2026 — SECRETOME REMODELING ANALYSIS PIPELINE")
    print("=" * 65)
    
    # Step 1: Download and parse data
    print("\n[1/7] DATA ACQUISITION & PARSING")
    if not os.path.exists("data_processed/expression_matrix.csv"):
        expr_df, metadata = parse_gse144605()
    else:
        print("  Loading cached data...")
        expr_df = pd.read_csv("data_processed/expression_matrix.csv", index_col=0)
        metadata = pd.read_csv("data_processed/metadata.csv")
    
    samples = list(metadata["sample_id"])
    
    # Step 2: Differential expression
    print("\n[2/7] DIFFERENTIAL EXPRESSION ANALYSIS")
    results, meta, expr, samples, probe_to_symbol = run_analysis()
    
    # Step 3: Pathway analysis
    print("\n[3/7] PATHWAY ANALYSIS")
    pw_df, conc_pw = run_pathways(results)
    
    # Step 4: Gene-level concordance
    print("\n[4/7] SECRETOME CONCORDANCE ANALYSIS")
    sec_df = run_concordance(results)
    
    # Step 5: In vivo validation
    print("\n[5/7] IN VIVO VALIDATION (GSE178121)")
    de_invivo, conc_cross = run_invivo(results)
    
    # Step 6: Generate all figures
    print("\n[6/7] GENERATING FIGURES")
    fig1_pca(expr_df, metadata, samples)
    fig2_volcanos(results)
    fig3_concordance(sec_df)
    fig4_pathways(pw_df, conc_pw)
    fig5_heatmap(expr_df, metadata, samples, probe_to_symbol)
    fig6_threecol_heatmap(results, probe_to_symbol)
    fig7_invivo(de_invivo, conc_cross)
    fig8_sample_distances(expr_df, metadata, samples)
    
    # Step 7: Summary
    print("\n[7/7] SUMMARY")
    print("=" * 65)
    n_tables = len([f for f in os.listdir("results/tables") if f.endswith(".csv")])
    n_figs = len([f for f in os.listdir("results/figures") if f.endswith(".png")])
    print(f"  Output tables : {n_tables} CSV files in results/tables/")
    print(f"  Output figures: {n_figs} PNG files in results/figures/")
    print(f"  Groups: {dict(metadata['group'].value_counts())}")
    
    # Key findings summary
    for cname in ["ASC_HG_vs_NG", "HRMVPC_HG_vs_NG"]:
        df = results[cname]
        n_sig = ((df["fdr"] < 0.05) & (df["logFC"].abs() > 1)).sum()
        print(f"  {cname}: {n_sig} DEGs (FDR<0.05, |FC|>1)")
    
    if len(sec_df) > 2:
        r, p = stats.pearsonr(sec_df["logFC_asc"], sec_df["logFC_peri"])
        print(f"  Secretome concordance: r={r:.3f}, p={p:.4f}")
    
    print("=" * 65)
    print("PIPELINE COMPLETE")
