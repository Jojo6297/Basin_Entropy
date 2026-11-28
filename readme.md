## "Basin entropy: a metric of microbial state-space diversity" by Jyoti Jyoti and Marc-Thorsten Hütt

**Publication: TBA**


## Overview

In microbial ecology, the conventional $\alpha$-, $\beta$-, and $\gamma$-diversity metrics quantify variations in taxonomic composition but do not capture the organisation of alternative stable states of the system. 
We propose _basin entropy_, a concept originating from the theory of Boolean networks, as a diversity metric capturing the organisation and predictability of a microbial community's stable states. 
Under the hypothesis that recurrent community configurations correspond to stable states of an underlying interaction network, the state-space is partitioned into basins associated with alternative community stable states (attractors).
Basin entropy is defined as the Shannon entropy of the basin weights associated with the binary attractors of the network; for real data, where attractors are represented by binarized microbial abundance patterns from metagenomic data, it is computed as an empirical estimator. 
We evaluate basin entropy on simulated Boolean networks of various topologies, assessing its robustness to reduced sample size and its relationship to network properties and the predictability of stable-state outcomes. 
To compare it systematically with other diversity metrics, we conduct three case studies using microbial datasets spanning human health and disease and microbial communities across soil pH-levels. 
Across the three studies, the empirical estimator of basin entropy separated the conditions comparably to, and in several cases better than, the existing diversity metrics. 
Our results indicate that basin entropy captures a distinct property of microbial communities -- the distribution of alternative stable states rather than taxonomic diversity alone, and can therefore complement existing diversity measures in characterising microbial communities.

This repository contains the scripts, functions, notebooks, and supplementary materials used in the analyses and figures presented in the paper.

### **Main directories**

- `applications/` – Jupyter notebooks for the three empirical applications. Each application includes the main analysis, robustness analysis, and statistical testing.
- `functions/` – Python functions for diversity metrics, general utilities, and Boolean network generation.
- `scripts/` – Scripts for network generation, attractor generation, entropy calculation, diversity calculation, and analysis of relationships between entropy and network properties.
- `manuscript_figures/` – Figures generated for the main manuscript, including analyses of network properties.
- `supplementary_data/` – Supplementary datasets and figures used in the paper.

## **Requirements**

The required Python packages are listed in `requirements.txt`. They can be installed using:

```
pip install -r requirements.txt
```

## **Running the analyses**

The scripts in `scripts/` cover the main simulation workflow, from Boolean network generation to attractor and entropy calculations. The empirical analyses are provided as Jupyter notebooks in the corresponding subdirectories of `applications/`.

Run the notebooks and scripts from the repository root so that relative file paths resolve correctly.


## **Data availability**
The empirical analyses use publicly available microbiome datasets. Their sources and access details are documented in the manuscript.

---
**Note:** This repository contains code, data, and figures associated with a manuscript currently awaiting publication. The repository may be updated as the work progresses. Please refer to the final published article for the definitive version of the results.
