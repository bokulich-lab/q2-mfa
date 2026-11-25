# Regenerates independent mixOmics references for fit tests and usage examples.
# Run with conda run -n rachis-multiomics-11.11.26 Rscript <this-file>.
# No q2_mfa conversion helpers are used to generate these expected values.
suppressPackageStartupMessages(library(mixOmics))
options(digits = 17)
invisible(Sys.setlocale("LC_COLLATE", "C"))
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
output_dir <- dirname(normalizePath(script))
data(nutrimouse)
excluded <- vapply(c("lin", "ref", "sun"), function(diet) {
    tail(which(nutrimouse$diet == diet), 2L)
}, integer(2))
sample_ids <- rownames(nutrimouse$gene)
retained <- sample_ids[-excluded]
blocks <- list(gene = nutrimouse$gene[retained, , drop = FALSE],
               lipid = nutrimouse$lipid[retained, , drop = FALSE])
diet <- nutrimouse$diet[-excluded]
design <- matrix(c(0, 0.9, 0.9, 0), 2, dimnames = list(names(blocks), names(blocks)))
set.seed(1)
model <- block.splsda(
    X = blocks, Y = diet, design = design, ncomp = 2,
    keepX = list(gene = c(5, 5), lipid = c(9, 5)),
    scale = TRUE, tol = 1e-6, max.iter = 100, near.zero.var = FALSE,
    all.outputs = TRUE, verbose.call = FALSE
)
performance <- perf(
    model, dist = "all", validation = "Mfold", folds = 5, nrepeat = 5,
    signif.threshold = 0.01, auc = TRUE, seed = 1,
    BPPARAM = BiocParallel::SerialParam(), progressBar = FALSE
)

# Writes provenance and one-based IDs in the exact fit output column order.
write_fixture <- function(name, table, source) {
    path <- file.path(output_dir, paste0(name, ".tsv"))
    header <- c(
        paste0("# Reference values generated independently in R with mixOmics ",
               packageVersion("mixOmics"), "."),
        "# Data: filtered nutrimouse dataset bundled with mixOmics; outcome: diet.",
        "# Dropped the last two mice in each of lin, ref, and sun in dataset order",
        paste0("# (sample IDs ", paste(sample_ids[excluded], collapse = ", "),
               ") from both blocks and the diet labels."),
        "# Retained 34 mice: coc = 8, fish = 8, lin = 6, ref = 6, sun = 6.",
        "# Model: ncomp = 2; keepX = list(gene = c(5, 5), lipid = c(9, 5)).",
        "# Design: gene-lipid = lipid-gene = 0.9; diagonal = 0; links to Y = 1.",
        "# scale = TRUE; tol = 1e-6; max.iter = 100; near.zero.var = FALSE.",
        "# Seed: 1. perf: Mfold, folds = 5, nrepeat = 5, dist = all, auc = TRUE.",
        "# perf: signif.threshold = 0.01; BiocParallel::SerialParam().",
        paste0("# Source: ", source),
        "# Reshaped only in R to fit output columns, with one-based row IDs."
    )
    connection <- file(path, open = "wt")
    on.exit(close(connection))
    writeLines(header, connection)
    table <- data.frame(id = as.character(seq_len(nrow(table))), table,
                        check.names = FALSE)
    write.table(table, connection, sep = "\t", quote = FALSE,
                row.names = FALSE, col.names = TRUE, na = "NA")
}

# Combines matrices while retaining their feature/sample and component labels.
component_tables <- function(tables, identifier) {
    do.call(rbind, lapply(names(tables), function(block) {
        matrix <- as.matrix(tables[[block]])
        table <- data.frame(
            identifier = rownames(matrix), block = block,
            matrix, check.names = FALSE
        )
        names(table)[1] <- identifier
        table
    }))
}

# Writes one row per block for summaries returned as component vectors.
component_vectors <- function(vectors) {
    matrix <- do.call(rbind, vectors)
    colnames(matrix) <- colnames(model$variates[[1]])
    data.frame(block = names(vectors), matrix, check.names = FALSE)
}

write_fixture("loadings", component_tables(model$loadings, "feature"),
              "model$loadings")
weights <- data.frame(block = names(model$X), model$weights, check.names = FALSE)
write_fixture("weights", weights, "model$weights")
write_fixture("prop-expl-var", component_vectors(model$prop_expl_var),
              "model$prop_expl_var")
ave <- component_vectors(c(
    model$AVE$AVE_X, model$AVE[c("AVE_outer", "AVE_inner")]
))
write_fixture("ave", ave, "model$AVE")

# Plot-derived references use the returned values, not Python equivalents.
pdf(file = tempfile(fileext = ".pdf"))
plot_values <- plotVar(model, comp = 1:2, plot = FALSE)
correlations <- do.call(rbind, lapply(names(blocks), function(block) {
    selected <- plot_values[as.character(plot_values$Block) == block, ]
    data.frame(feature = selected$names, block = block,
               comp1 = selected$x, comp2 = selected$y)
}))
write_fixture("feature-component-correlation", correlations,
              "plotVar(model, comp = 1:2, plot = FALSE): x and y coordinates")
for (components in list(1L, 1:2)) {
    similarity <- circosPlot(model, comp = components, cutoff = 0)
    labels <- do.call(rbind, lapply(names(blocks), function(block) {
        loadings <- model$loadings[[block]][, components, drop = FALSE]
        data.frame(block = block,
                   feature = rownames(loadings)[rowSums(abs(loadings)) != 0])
    }))
    # circosPlot removes block suffixes when feature names are unique.
    keys <- labels$feature
    similarity <- similarity[keys, keys, drop = FALSE]
    pairs <- which(upper.tri(similarity), arr.ind = TRUE)
    pairs <- pairs[order(pairs[, 1], pairs[, 2]), , drop = FALSE]
    table <- data.frame(block_1 = labels$block[pairs[, 1]],
                        feature_1 = labels$feature[pairs[, 1]],
                        block_2 = labels$block[pairs[, 2]],
                        feature_2 = labels$feature[pairs[, 2]],
                        similarity = similarity[pairs])
    name <- if (length(components) == 1) "feature-similarity-comp1" else "feature-similarity"
    write_fixture(name, table,
                  paste0("circosPlot(model, comp = ", paste(components, collapse = ":"),
                         ", cutoff = 0): upper triangle in row order"))
}
consensus <- do.call(rbind, lapply(c("average", "weighted.average"), function(method) {
    points <- plotIndiv(model, comp = 1:2, blocks = method)$df
    data.frame(sample = points$names, block = gsub(".", "_", method, fixed = TRUE),
               comp1 = points$x, comp2 = points$y)
}))
write_fixture("scores", rbind(component_tables(model$variates, "sample"), consensus),
              'model$variates and plotIndiv(model, comp = 1:2, blocks = "average" / "weighted.average")$df')
dev.off()

stable <- performance$features$stable
frequencies <- do.call(rbind, lapply(stable, function(repeat_result) {
    do.call(rbind, lapply(names(repeat_result), function(block) {
        do.call(rbind, lapply(seq_along(repeat_result[[block]]), function(component) {
            values <- repeat_result[[block]][[component]]
            data.frame(block = block, feature = names(values), component = component,
                       frequency = as.numeric(values))
        }))
    }))
}))
stability <- aggregate(frequency ~ feature + block + component, frequencies, sum)
stability$frequency <- stability$frequency / length(stable)
stability <- reshape(stability, idvar = c("feature", "block"), timevar = "component",
                     v.names = "frequency", direction = "wide")
names(stability) <- sub("^frequency\\.", "comp", names(stability))
stability[is.na(stability)] <- 0
stability <- stability[order(stability$feature, stability$block), ]
write_fixture("feature-stability", stability,
              "perf$features$stable: summed frequencies / all 5 repeats, including omitted repeats as zero")
auc <- do.call(rbind, lapply(seq_along(performance$auc), function(component) {
    values <- performance$auc[[component]]
    data.frame(component = component, contrast = rownames(values),
               auc = values[, "AUC"], p_value = values[, "p-value"])
}))
write_fixture("auc", auc,
              "perf$auc (mixOmics-returned AUC summaries, not held-out CV ROC coordinates)")
for (vote in c("MajorityVote", "WeightedVote")) {
    means <- performance[[paste0(vote, ".error.rate")]]
    sds <- performance[[paste0(vote, ".error.rate.sd")]]
    errors <- do.call(rbind, lapply(names(means), function(distance) {
        values <- means[[distance]]
        deviations <- sds[[distance]][rownames(values), colnames(values), drop = FALSE]
        data.frame(distance = distance,
                   class = rep(rownames(values), each = ncol(values)),
                   component = rep(seq_len(ncol(values)), nrow(values)),
                   mean = as.vector(t(values)), sd = as.vector(t(deviations)))
    }))
    name <- if (vote == "MajorityVote") "error-rate-majority" else "error-rate-weighted"
    write_fixture(name, errors, paste0("perf$", vote, ".error.rate and .error.rate.sd"))
}
