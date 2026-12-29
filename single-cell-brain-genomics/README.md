# Cell-label transfer across the human cortex

A brain cell atlas groups cells by the genes they express. RNA counts from a nucleus give a partial picture of that activity. Here the question is whether a model can learn those group labels in one part of the cortex and recover them in another. Holding out every nucleus from a test donor avoids giving the model training examples from that person.

I tested whether a cell subclass learned from gene expression in one region of the human cortex can be recovered in another region for donors the model has never seen. I used the Seattle Alzheimer’s Disease Brain Cell Atlas (SEA-AD) to compare middle temporal gyrus (MTG) with dorsolateral prefrontal cortex (DLPFC, called DFC in the source files). I trained and tested in both directions on real postmortem single-nucleus RNA-seq data.

[Static project page](site/index.html) · [Aggregate metrics and fold audit](site/metrics.json) · [Input provenance](site/provenance.json)

## Results

The bounded dataset has **12,173 nuclei, 36,601 shared genes, 24 atlas subclasses, and eight paired donors**. DLPFC training transferred to 5,442 MTG nuclei. MTG training transferred to 6,731 DLPFC nuclei.

The scores measure agreement with published SEA-AD labels. I selected the eight donors with the smallest paired files, six of whom SEA-AD flagged as severely affected. I used each nucleus’s supplied label to cap each donor-region-subclass group at 40 nuclei. Using known labels this way changes which nuclei get evaluated and how frequently each subclass appears. The scores describe this deliberately label-conditioned sample.

| Train → test | Method | Accuracy | Macro F1 | Donor macro F1 median (range) |
| --- | --- | ---: | ---: | ---: |
| DLPFC → MTG | Nearest centroid | 97.3% | 95.1% | 96.3% (94.2%–98.4%) |
| DLPFC → MTG | Logistic regression | 98.6% | 98.7% | 98.5% (97.5%–99.5%) |
| DLPFC → MTG | MapMyCells + crosswalk | 95.1% | 94.2% | 94.3% (92.8%–96.2%) |
| MTG → DLPFC | Nearest centroid | 95.7% | 94.2% | 94.7% (92.7%–97.8%) |
| MTG → DLPFC | Logistic regression | 97.4% | 96.2% | 97.4% (95.2%–98.5%) |
| MTG → DLPFC | MapMyCells + crosswalk | 93.3% | 87.2% | 89.0% (84.4%–94.1%) |

Logistic regression recovered the atlas labels most consistently in both directions in this subset. Its largest MTG → DLPFC error was assigning **61 of 320 L4 IT** nuclei to L5 IT. It identified **11 of 22 Sst Chodl** nuclei in DLPFC, with 10 of the 11 errors assigned to Sst. MapMyCells plus crosswalk identified **91 of 223 L6 CT** nuclei in DLPFC and assigned the other 132 to L6b. These counts show how common and rare subclasses contribute differently to pooled accuracy and macro F1.

Reversing the transfer direction changes both the nuclei available for training and the composition of the held-out targets. The difference in scores cannot isolate a regional effect. The MapMyCells score combines its Whole Human Brain assignments with our source-trained crosswalk, so the comparison evaluates these particular pipelines. An overall ranking of mapper quality would require further reference and task comparisons.

MapMyCells used a cluster-level match for 4,981 of 5,442 MTG test nuclei and 6,036 of 6,731 DLPFC test nuclei. It fell back to a supercluster for 461 MTG and 639 DLPFC nuclei, and to the source majority for 56 DLPFC nuclei. The mapper ignored 55 reference markers absent from the query and used ancestor markers for sparsely covered branches.

![Donor macro F1 by transfer direction and model](site/figures/donor-spread.png)

[Subclass recall, DLPFC → MTG](site/figures/class-recall-1.png) · [Subclass recall, MTG → DLPFC](site/figures/class-recall-2.png)

## Data and split

- The source is the **June 22, 2026 SEA-AD Multiregion final-nuclei release**. Each input is a public donor-region H5AD. The target is the atlas’s published `Subclass` field. The pipeline takes raw UMI counts from `layers["UMIs"]`, verifies consistent gene identifiers across source files, and writes a sparse AnnData object with donor, region, and subclass. Source embeddings and normalized expression are excluded. [Release notes](https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/Changelog.html) · [SEA-AD methods preprint](https://doi.org/10.64898/2026.07.01.734821)
- The accessible release has 84 MTG and 80 DFC donor objects, with 80 donors in both. I ranked paired donors by the combined byte size of their two files, using donor ID to break ties, and kept eight. For each donor, region, and subclass, I kept up to 40 nuclei with the lowest sorted source cell IDs among those marked as used in analysis when that annotation was available. The saved provenance lists the exact files, their S3 version IDs, sizes, and SHA-256 hashes, the donor roster version, and the retained counts. [Public S3 dataset](https://registry.opendata.aws/allen-sea-ad-atlas/) · [Provenance manifest](site/provenance.json)
- Sorting donor IDs and assigning them round-robin creates five folds once across both regions. In each direction, the fit uses source-region nuclei from donors outside the entire held-out fold. Evaluation uses target-region nuclei from that fold. The opposite-region nuclei from a held-out donor never inform that fold’s fit or label crosswalk. Each target nucleus is scored once per method. The fixed settings use no validation split or hyperparameter search.

## Methods

1. **Nearest centroid.** Scanpy normalizes each nucleus to 10,000 total counts, followed by `log1p`. In each training partition, select up to 2,000 genes by variance, standardize them, and fit up to 50 principal components. Project held-out nuclei using the source training transformation and assign the nearest Euclidean subclass centroid. [Scanpy normalization](https://scanpy.scverse.org/en/1.11.x/generated/scanpy.pp.normalize_total.html) · [AnnData data model](https://anndata.scverse.org/en/stable/generated/anndata.AnnData.html)
2. **Logistic regression.** Fit an L2-regularized multinomial model with `C=1` and the LBFGS solver on the same training components. Both models share preprocessing and see the same held-out nuclei. [scikit-learn LogisticRegression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)
3. **MapMyCells with Whole Human Brain.** The pinned Allen mapper (MapMyCells, RRID:SCR_024672) runs locally against the 2024-08-31 Whole Human Brain archive derived from Siletti et al. Only raw counts and gene and nucleus IDs enter the query. The frozen reference uses a different label system, so each fold learns a crosswalk on the source training nuclei. For a Whole Human Brain cluster with at least five source examples, predict its most common SEA-AD subclass. Otherwise use its supercluster under the same support rule, then the global source majority subclass. Ties are resolved lexicographically. Fold audits count each level of fallback. [Siletti et al.](https://pubmed.ncbi.nlm.nih.gov/37824663/) · [MapMyCells methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060854/) · [Allen mapper and reference assets](https://github.com/AllenInstitute/cell_type_mapper/blob/main/docs/input_data_files/running_online_taxonomies_locally.md)

### What is independent about the reference?

The MapMyCells SEA-AD MTG and Multiregion references draw directly from the SEA-AD cohort and were excluded. The Whole Human Brain archive metadata traces its expression inputs to the March 2024 release. Its public roster lists four donor IDs, none among the 84 IDs on the corrected SEA-AD Multiregion roster. The original Whole Human Brain paper describes three donors. The roster comparison uses the four catalog entries conservatively. The 2026 SEA-AD release also corrects one library previously attributed to a Whole Human Brain donor ID. [Allen reference taxonomies](https://brain-map.org/bkp/analyze/mapmycells/taxonomies) · [Whole Human Brain catalog](https://alleninstitute.github.io/abc_atlas_access/descriptions/WHB-10Xv3.html) · [SEA-AD corrections](https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/Changelog.html)

The SEA-AD **evaluation donors** are disjoint from the Whole Human Brain reference donors. The published SEA-AD labels nevertheless descend from a BRAIN Initiative neurotypical MTG reference with tissue shared with Whole Human Brain. MapMyCells plus the source-trained crosswalk is a comparison against atlas annotations, and agreement can reflect that shared taxonomy lineage. [SEA-AD atlas methods](https://pubmed.ncbi.nlm.nih.gov/39402379/) · [BRAIN Initiative donor-by-dataset table](https://data.nemoarchive.org/biccn/grant/u01_lein/lein/transcriptome/sncell/10x_v3/human/raw/Human_Donors_By_Dataset.csv)

## How to read the metrics

- **Accuracy** weights every held-out nucleus equally. **Macro F1** and **balanced accuracy** weight each subclass observed in the relevant target set equally. Balanced accuracy is mean recall. For each supported class, F1 uses its precision and recall. The per-class table also gives held-out support, and full confusion counts are in the JSON with rows for atlas labels and columns for predictions.
- **Donor variability** is shown as one out-of-fold score per donor, direction, and method. Donor macro F1 includes the subclasses observed in that donor’s target nuclei. Comparisons between donor scores can therefore reflect differences in both recognition difficulty and subclass composition. Medians and ranges describe this sample.
- If a target subclass is absent from a source training fold, the test nuclei remain in the denominator and count as errors. The fold audit explicitly identifies such labels.

## Limitations

SEA-AD assigned labels with a broader atlas workflow that included the evaluation cohort. External validation of cell identity remains open. Small file sizes can reflect lower yields or technical and biological differences. Performance across the rest of the atlas or in a naturally sampled clinical cohort remains untested.

## Reproduce

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run from this project directory. The analysis and mapper both run on CPU. Data access is public and anonymous.

Allow **10 GB of free disk space** for a fresh compact run. This is a conservative allowance based on the measured files and the mapper’s staging behavior. The 16 SEA-AD inputs total 2.25 GB, the bounded AnnData and mapper query total 0.50 GB, the compact reference occupies 1.81 GB, and the installed environment occupies about 1.04 GB on the verification machine. MapMyCells stages one extra copy each of the compact reference and the query during execution. These files account for about 7.8 GB including staging, and the allowance leaves room for the package cache and smaller outputs.

The default mapper fetches about 1.73 GB of expression statistics plus small metadata from the versioned Whole Human Brain object using byte ranges. The full reference and ad hoc range probes used during development are outside this workflow and the package.

```sh
uv sync --locked --python 3.12 --extra mapmycells
uv run --locked --extra mapmycells python prepare_data.py --source-manifest site/provenance.json
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --locked --extra mapmycells python mapmycells_predict.py
uv run --locked --extra mapmycells python benchmark.py \
  --mapmycells-assignments data/mapmycells/assignments.csv
uv run --locked --extra mapmycells python build_site.py
uv run --locked --extra mapmycells python -m pytest -q
```

The source manifest fixes the ordered donor-region files and nucleus cap. Preparation checks every source SHA-256 before making the bounded AnnData. The two expression baselines can also run without the MapMyCells extra by omitting the mapper command and the `--mapmycells-assignments` option.

The data directory holds temporary raw inputs, the bounded H5AD, and local mapper outputs. The repository includes only source, aggregate results, provenance, and static assets. Rebuilding the page consumes the aggregate benchmark JSON and the run provenance.

## Sources and reuse

The SEA-AD processed S3 dataset was accessed December 29, 2026. The AWS registry points to the Allen Institute Terms of Use and the ABC Atlas catalogs list CC BY-NC 4.0 for the Multiregion and Whole Human Brain data. Attribute the dataset and the primary publications upon reuse and follow the noncommercial terms. Code, tables, and figures here accompany an independent portfolio analysis. [SEA-AD AWS registration](https://registry.opendata.aws/allen-sea-ad-atlas/) · [SEA-AD 2026 preprint](https://doi.org/10.64898/2026.07.01.734821) · [Allen companion repository](https://github.com/AllenInstitute/SEA-AD_Multiregion_2026) · [SEA-AD 2024 article](https://pubmed.ncbi.nlm.nih.gov/39402379/) · [Whole Human Brain study](https://pubmed.ncbi.nlm.nih.gov/37824663/) · [Allen terms](https://alleninstitute.org/legal/terms-of-use) · [Allen citation policy](https://alleninstitute.org/legal/citation-policy/)
