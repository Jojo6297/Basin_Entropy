library(DOSE)
library(DO.db)
library(GOSemSim)
library(dplyr)
library(AnnotationDbi)

library(textstem)

diseases <- read.table("disease_list.txt")
diseases <- diseases$V1
diseases_split <- unlist(strsplit(diseases, "\\|"))

manual_codes = read.table("disease_switch_terms.tsv", sep ='\t')

# ----------------------------
# Clean normalize function
# ----------------------------
normalize_term <- function(x) {
  x <- tolower(x)
  x <- gsub("[[:punct:]]", " ", x)
  x <- gsub("\\s+", " ", x)
  x <- trimws(x)
  x <- lemmatize_strings(x)
  x
}

# ----------------------------
# Function specifically for cleaning synonyms
# ----------------------------
clean_synonyms <- function(syn_list) {
  if(length(syn_list) == 0) return(character(0))
  
  # Split each element by any commas or semicolons (if needed)
  syn_split <- unlist(strsplit(syn_list, "[,;]"))
  
  # Clean each element
  cleaned <- sapply(syn_split, function(x) {
    x <- tolower(x)
    x <- gsub("\\b(exact|related)\\b", "", x)       # remove labels
    x <- gsub("\\[.*?\\]", "", x)                   # remove bracketed codes
    x <- gsub("\\bdoid\\s*\\d+\\b", "", x)          # remove DOIDs
    x <- gsub("[[:punct:]]", " ", x)                # punctuation → space
    x <- gsub("\\s+", " ", x)                       # normalize spaces
    trimws(x)
  })
  
  # Remove empty strings and duplicates
  unique(cleaned[cleaned != ""])
}

# ----------------------------
# Build DO dataframe
# ----------------------------
do_data <- lapply(as.list(DOTERM), function(x) {
  data.frame(
    DOID = DOID(x),
    Term = Term(x),
    Synonym = I(list(Synonym(x))),
    stringsAsFactors = FALSE
  )
})

do_df <- do.call(rbind, do_data)

# Normalize Terms
do_df$Term_norm <- normalize_term(do_df$Term)

# Normalize Synonyms (fully cleaned + normalized)
do_df$Synonym_norm <- lapply(do_df$Synonym, clean_synonyms)

# ----------------------------
# Optional: remove empty strings from Synonym_norm
# ----------------------------
do_df$Synonym_norm <- lapply(do_df$Synonym_norm, function(x) x[x != ""])

##########################################################

non_disease_terms <- c("healthy", "burn")

getDOID_hybrid <- function(disease_name, max_dist = 0.05) {
  
  disease_norm <- normalize_term(disease_name)
  
  # Reject known non-disease terms immediately
  if (disease_norm %in% non_disease_terms) {
    return(data.frame(DOID = NA, Term = NA))
  }
  
  # ---- 1. Exact match on Term
  exact_term <- which(do_df$Term_norm == disease_norm)
  if (length(exact_term) > 0) {
    return(do_df[exact_term[1], c("DOID", "Term")])
  }
  
  # ---- 2. Exact match on Synonyms
  exact_syn <- which(sapply(do_df$Synonym_norm, function(s)
    disease_norm %in% s))
  
  if (length(exact_syn) > 0) {
    return(do_df[exact_syn[1], c("DOID", "Term")])
  }
  
  # ---- 3. Fuzzy match on Term (choose best match)
  term_matches <- agrep(disease_norm,
                        do_df$Term_norm,
                        max.distance = max_dist)
  
  if (length(term_matches) > 0) {
    # Compute actual edit distances for matched subset
    dists <- adist(disease_norm,
                   do_df$Term_norm[term_matches])
    best_idx <- term_matches[which.min(dists)]
    
    return(do_df[best_idx, c("DOID", "Term")])
  }
  return(data.frame(DOID = NA, Term = NA))
}

##########################################################
# Preserve original row ID
diseases_df <- data.frame(
  OriginalRow = seq_along(diseases),
  OriginalString = diseases,
  stringsAsFactors = FALSE
)


# Split while preserving row index
split_df <- do.call(rbind,
                    lapply(seq_along(diseases), function(i) {
                      parts <- unlist(strsplit(diseases[i], "\\|"))
                      data.frame(
                        OriginalRow = i,
                        Disease_Split = parts,
                        stringsAsFactors = FALSE
                      )
                    })
)


lookup <- setNames(manual_codes$V2, manual_codes$V1)

split_df$Disease_Updated <- ifelse(
  split_df$Disease_Split %in% names(lookup),
  lookup[split_df$Disease_Split],
  split_df$Disease_Split
)


##########################################################
# DO mapping
mapping_results <- lapply(split_df$Disease_Updated, getDOID_hybrid)

mapping_df <- do.call(rbind, mapping_results)

split_df$DOID <- mapping_df$DOID
split_df$DO_Term <- mapping_df$Term

##########################################################
# Merge Back to Original Rows

final_summary <- split_df %>%
  group_by(OriginalRow) %>%
  summarise(
    OriginalString = first(diseases[OriginalRow]),
    SplitDiseases = paste(Disease_Split, collapse = " | "),
    UpdatedDiseases = paste(Disease_Updated, collapse = " | "),
    DO_Terms = paste(unique(na.omit(DO_Term)), collapse = " | "),
    DO_IDs = paste(unique(na.omit(DOID)), collapse = " | ")
  )

##########################################################

# write.table(split_df,
#             "disease_split_mapping.tsv",
#             sep = "\t",
#             row.names = FALSE,
#             quote = FALSE)

##########################################################

write.table(final_summary,
            "disease_original_mapping_summary.tsv",
            sep = "\t",
            row.names = FALSE,
            quote = FALSE)
