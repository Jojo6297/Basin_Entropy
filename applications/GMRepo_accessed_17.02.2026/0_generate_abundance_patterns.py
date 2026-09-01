import pandas as pd
import numpy as np
import os 
from collections import Counter
import sys
from pathlib import Path

# Parent directory
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from config import GMREPO_DIR

DATA_DIR = GMREPO_DIR / "data"

# Parameter selection of data from GMRepo
type = 'all' #'AMPLICON' #'Metagenomics'
freq = 400
taxa = "genus"

samp_num = 50
ABUND_DIR = DATA_DIR / "abundance" / f"SampleNum.{samp_num}"
os.makedirs(ABUND_DIR, exist_ok=True)


# Replace inconsistent disease names
disease_groups = {
    "Healthy": ["Healthy", "Health", "Generally healthy"],
    "Crohn's Disease": ["Crohn Disease","Crohn's disease",],
    "Ulcerative Colitis": ["Colitis, Ulcerative","Colitis  Ulcerative",],
    "Non-alcoholic Fatty Liver Disease": ["Non-alcoholic fatty liver disease","Non-alcoholic Fatty Liver Disease",],
    "Osteoporosis": ["Osteoporosis","Osteoporosis, Postmenopausal",],
    "Diabetes Mellitus Type 1": ["Diabetes Mellitus, Type 1",],
    "Diabetes Mellitus Type 2": ["Diabetes Mellitus, Type 2","Diabetic",],
    "Gestational Diabetes": ["Diabetes, Gestational",],
    "Prediabetes": ["pre-diabetes",],
    "Parkinson's Disease": ["Parkinson Disease",],
    "Inflammatory Bowel Disease": ["Inflammatory Bowel Diseases",],
    "Irritable Bowel Syndrome": ["IBS",],
    "Anorexia Nervosa": ["Anorexia Nervosa","Anorexia",],
    "Chronic Kidney Disease": ["Kidney Failure, Chronic","Renal Insufficiency, Chronic",],
    "'Colorectal Neoplasms'": ["Colorectal cancer",],
    }

replace_dict = {
    value: key
    for key, values in disease_groups.items()
    for value in values
}


abund_df = pd.read_table(DATA_DIR / "species_abundance.txt", index_col=0, low_memory=False)

# Filter for one rank (genus/species)
df_species = abund_df[abund_df['taxon_rank_level'] == taxa]
df_species['ncbi_taxon_id'] = df_species['ncbi_taxon_id'].astype('object')

# Create abundance table by pivoting
abundance_table = df_species.pivot_table(
    index='ncbi_taxon_id',
    columns='accession_id',
    values='relative_abundance',
    aggfunc='sum'     # if taxon–sample pair appears multiple times, sum them.
)


projects = pd.read_table(DATA_DIR / "sample_to_run_info.txt", sep = '\t', low_memory=False)
projects = projects[projects.columns[projects.isna().sum(axis = 0) != projects.shape[0]]]
if type == 'all':
    projects = projects.copy(deep=True)
else:
    projects = projects[projects['experiment_type'] == type]

projects = projects[projects.columns[projects.isna().sum(axis = 0) != projects.shape[0]]].reset_index(drop=True)
projects_copy = projects.copy(deep=True)
projects_copy['phenotype'] = projects_copy['phenotype'].replace(replace_dict)


# Map phenotype to disease IDs, drop remaining nan samples
pheno_to_disease = (
    projects_copy.dropna(subset=['phenotype', 'disease'])
       .drop_duplicates('phenotype')
       .set_index('phenotype')['disease']
)
projects_copy['disease'] = projects_copy['disease'].fillna(projects_copy['phenotype'].map(pheno_to_disease))
projects_copy = projects_copy.dropna(subset=['disease'])

# Diseases with number of samples >= <freq>
disease_states = [k for k,v in sorted(Counter(projects_copy['phenotype']).items(), key=lambda x:x[1], reverse=True) if v >= freq]


# Create dict containing all projects with sample size >= <samp_num> for all selected diseases
disease_project_dict = {}
for disease in disease_states:
    disease_df = projects_copy[projects_copy['phenotype'] == disease]
    disease_project_dict[disease] = [(k,v) for k,v in sorted(Counter(disease_df['project_id']).items()
                                                             , key=lambda x:x[1], reverse=True) if v >= samp_num]


#disease_project_dict_trim = {k:sorted(v, key=lambda x:x[1], reverse=True)[:30] for k,v in disease_project_dict.items()}

n = 0
for k,value_list in disease_project_dict.items():
    n += 1
    m = 0
    for v in value_list:
        run_ids = projects_copy[(projects_copy['project_id'] == v[0]) & (projects_copy['phenotype'] == k)]['run_id'].tolist()
        intersect_run_ids = list(np.intersect1d(run_ids, abundance_table.columns))
        sample_df = abundance_table.loc[:,intersect_run_ids]

        filtered_sample_df = sample_df.loc[sample_df.sum(axis = 1) != 0,:]
        if len(intersect_run_ids) >= samp_num:
            m += 1
            filtered_sample_df.to_csv(ABUND_DIR / f"{n}.{k}_{m}.{v[0]}_{len(intersect_run_ids)}.csv")