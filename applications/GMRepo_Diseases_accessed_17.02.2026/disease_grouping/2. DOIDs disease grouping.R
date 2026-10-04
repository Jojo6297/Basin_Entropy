#install.packages("ontologyIndex")

library(ontologyIndex)
library(dplyr)


do <- get_ontology(
  "https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo",
  propagate_relationships = "is_a"
)


# ----------------------------
# Load your data
# ----------------------------

summary_df <- read.table(
  "disease_original_mapping_summary.tsv",
  sep = "\t",
  header = TRUE,
  stringsAsFactors = FALSE,
  na.strings = c("", "NA"),
  quote = "",
  fill = TRUE,
  comment.char = ""
)


#grep("cancer", do$name, ignore.case = TRUE, value = TRUE)

do$name[do$ancestors[["DOID:14330"]]]

groups <- c(
  CellularProliferation = "DOID:14566",
  Infectious = "DOID:0050117",
  Neurological = "DOID:863",
  Respiratory = "DOID:2945",
  Metabolic = "DOID:0014667",
  Genetic = "DOID:630",
  Gastrointestinal = "DOID:77",
  ImmuneSystem = "DOID:2914"
)


# # Check that your DOIDs exist
# summary_df$DO_IDs[2]
# "DOID:235" %in% do$id


assign_group <- function(x) {
  
  if (is.na(x) || trimws(x) == "")
    return("Other/Unclassified")
  
  # A row can contain multiple DOIDs separated by |
  doids <- trimws(unlist(strsplit(x, "\\|")))
  doids <- doids[doids != "" & doids != "NA"]
  
  # Collect ancestors of all DOIDs
  ancestors <- unique(
    unlist(
      lapply(doids, function(id) {
        
        if (!id %in% do$id)
          return(character(0))
        
        do$ancestors[[id]]
      })
    )
  )
  
  # Find which broad groups are ancestors
  matched <- names(groups)[groups %in% ancestors]
  
  if (length(matched) == 0)
    return("Other/Unclassified")
  
  paste(matched, collapse = ";")
}

summary_df$DiseaseGroup <- sapply(
  summary_df$DO_IDs,
  assign_group
)

# ----------------------------
# Inspect result
# ----------------------------

table(summary_df$DiseaseGroup)

head(
  summary_df[, c("OriginalString", "DO_IDs", "DiseaseGroup")]
)

# ----------------------------
# Save
# ----------------------------

write.table(
  summary_df[, c("OriginalString", "DO_Terms", "DO_IDs", "DiseaseGroup")],
  "disease_groups.tsv",
  sep = "\t",
  row.names = FALSE,
  quote = FALSE
)
