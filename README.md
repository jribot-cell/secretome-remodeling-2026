# Secretome Remodeling Under Hyperglycemia

## Ribot 2026 — Complete Analysis Pipeline

**Paper**: *Hyperglycemia Does Not Induce a Uniform Stromal Response: Computational Dissection of the Secretome Program in Adipose Stromal Cells Versus Retinal Pericytes*

**Author**: Jonathan Ribot, Independent Researcher

---

## Project Structure

```
diabetes_secretome_project/
├── analysis_pipeline.py          ← Main analysis script (run this)
├── README.md                     ← This file
├── manuscript/
│   └── Ribot_2026_Secretome_Manuscript.docx  ← Full manuscript draft
├── data_raw/                     ← Raw GEO data (auto-downloaded)
├── data_processed/               ← Processed expression matrices
├── results/
│   ├── tables/                   ← CSV result tables
│   └── figures/                  ← PNG figures (8 total)
```

## Requirements

- Python 3.9+
- Internet access (to download GEO data from NCBI)

### Install dependencies

```bash
pip install numpy scipy pandas matplotlib seaborn scikit-learn
```

## Quick Start

```bash
cd diabetes_secretome_project
python analysis_pipeline.py
```

The script will:

1. Download GSE144605 from NCBI GEO (Clariom S Human microarray)
2. Download GPL28102 probe annotation
3. Parse metadata and assign experimental groups (ASC_NG, ASC_HG, HRMVPC_NG, HRMVPC_HG)
4. Run limma-eBayes differential expression (Python implementation of Smyth 2004)
5. Analyze secretome gene panel (60+ genes, 12 functional categories)
6. Compute ASC–HRMVPC concordance analysis
7. Attempt cross-species validation with GSE178121 (STZ mouse retina scRNA-seq)
8. Generate all 8 publication-ready figures

## Key Findings

- **Cell-type identity dominates**: PCA shows clear cell-type separation, minimal glucose effect
- **Discordant glucose responses**: Pearson r ≈ −0.087 between ASC and HRMVPC secretome responses
- **Pathway divergence**: Pro-inflammatory, chemokine, and ECM pathways show opposing trends
- **In vivo validation**: TIMP3, SPP1, PLAU reach FDR significance in diabetic mouse pericytes
- **Cross-species concordance**: 2.4:1 ratio, FDR-significant genes all directionally concordant

## Statistical Methods

The analysis implements the complete limma empirical Bayes framework:
- Ordinary least squares per gene
- Empirical Bayes variance moderation (prior df and variance estimated from data)
- Moderated t-tests with Benjamini-Hochberg FDR correction
- Four contrasts: within-cell-type glucose effects + between-cell-type comparisons

## Datasets

| Dataset    | Platform          | Type         | Samples |
|-----------|-------------------|--------------|---------|
| GSE144605 | Clariom S Human   | Microarray   | 12 (2 cell types × 2 conditions × 3 reps) |
| GSE178121 | 10X Chromium      | scRNA-seq    | ~14,000 cells (Control + STZ mouse retina) |

## GSE178121 Note

GSE178121 supplementary data may need manual download:
1. Go to https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE178121
2. Download `GSE178121_counts_matrix.csv.gz`
3. Place in `data_raw/`

The pipeline will skip in vivo validation if this file is not available.

## Citation

If you use this code, please cite:

> Ribot J (2026). Hyperglycemia does not induce a uniform stromal response: computational dissection of the secretome program in adipose stromal cells versus retinal pericytes. [Preprint/Journal].

And the original wet-lab work:

> Ribot J, Caliaperoumal G, Paquet J, Boisson-Vidal C, Petite H, Nassiri F (2017). Type 2 diabetes alters mesenchymal stem cell secretome composition and angiogenic properties. J Cell Mol Med. 21(2):349-363.

## License

This code is provided for academic use.
