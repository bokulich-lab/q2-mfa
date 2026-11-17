# ----------------------------------------------------------------------------
# Copyright (c) 2026, Bokulich Laboratories.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# ----------------------------------------------------------------------------
from importlib.resources import files

import pandas as pd
from q2_types.feature_table import FeatureTable, Unconstrained
from rachis import Artifact, Metadata, ResultCollection
from rpy2.robjects import conversion, default_converter, pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

from q2_mfa.pls.select_features_block_splsda import _serialize_feature_selection
from q2_mfa.pls.types import (
    AssociationMatrix,
    PLSComponentSelection,
    PLSFeatureSelection,
)

base = importr("base")
mixomics = importr("mixOmics")

# Drop the last two mice in dataset order from each of lin, ref, and sun.
# With eight mice per diet, the scaled diet indicators have tied leading
# singular values. Numerical differences between macOS and Linux can then
# lead DIABLO to start from different singular vectors and fit different models.
# The resulting counts (8, 8, 6, 6, 6) and the five stratified folds used in
# every example give a unique leading singular value in the full dataset and
# in every possible training split.
_NUTRIMOUSE_EXCLUDED_IDS = ["27", "33", "34", "37", "39", "40"]


def nutrimouse_tables_factory():
    data = mixomics.__rdata__.fetch("nutrimouse")["nutrimouse"]
    sample_ids = pd.Index(base.rownames(data.rx2("gene"))).drop(
        _NUTRIMOUSE_EXCLUDED_IDS
    )
    tables = {}
    for block in ("gene", "lipid"):
        data_frame = base.as_data_frame(data.rx2(block))
        with localconverter(default_converter + pandas2ri.converter):
            table = conversion.get_conversion().rpy2py(data_frame)
        table.index = pd.Index(table.index.astype(str), name="sample-id")
        tables[block] = Artifact.import_data(
            FeatureTable[Unconstrained], table.loc[sample_ids]
        )
    return ResultCollection(tables)


def nutrimouse_metadata_factory():
    data = mixomics.__rdata__.fetch("nutrimouse")["nutrimouse"]
    sample_ids = list(base.rownames(data.rx2("gene")))
    diets = list(base.as_character(data.rx2("diet")))
    metadata = pd.DataFrame(
        {"diet": diets}, index=pd.Index(sample_ids, name="sample-id")
    )
    return Metadata(metadata.drop(index=_NUTRIMOUSE_EXCLUDED_IDS))


def nutrimouse_tuned_ncomp_factory():
    """Imports an illustrative artifact choosing two components for weighted BER."""
    fixture = files("q2_mfa.pls.types.tests") / "data" / "pls-tune-components"
    return Artifact.import_data(PLSComponentSelection, str(fixture))


def nutrimouse_association_matrix_factory():
    design = pd.DataFrame(
        [[0.0, 0.9], [0.9, 0.0]],
        index=pd.Index(["gene", "lipid"], name="id"),
        columns=["gene", "lipid"],
    )
    return Artifact.import_data(AssociationMatrix, design)


def nutrimouse_fit_feature_selection_factory():
    selected = pd.DataFrame(
        {"gene": [5, 5], "lipid": [9, 5]},
        index=pd.Index([1, 2], name="component"),
    )
    error_rates = pd.DataFrame(
        columns=["component", "mean", "sd", "keepx_gene", "keepx_lipid"],
        dtype=float,
    )
    return Artifact.import_data(
        PLSFeatureSelection, _serialize_feature_selection(error_rates, selected)
    )


def select_features_block_splsda_nutrimouse(use):
    use.comment(
        "Use the mixOmics Nutrimouse gene and lipid blocks for 34 mice with diet "
        "group sizes of 8, 8, 6, 6, and 6. Tune feature counts using five repeats "
        "of five-fold cross-validation and a gene/lipid association weight of 0.9. "
        "Test 5, 10, and 15 genes and 10 and 15 lipids. "
        "An illustrative prebuilt component-selection artifact supplies two "
        "components for weighted BER. The numbers of folds and repeats are kept "
        "low for illustration. Increase both for a real analysis."
    )
    use.comment("DOI: https://doi.org/10.1002/hep.21510")
    tables = use.init_artifact_collection(
        "nutrimouse_tables", nutrimouse_tables_factory
    )
    metadata = use.init_metadata("nutrimouse_metadata", nutrimouse_metadata_factory)
    diet = use.get_metadata_column("diet", "diet", metadata)
    tuned_ncomp = use.init_artifact(
        "nutrimouse_tuned_ncomp", nutrimouse_tuned_ncomp_factory
    )
    design_matrix = use.init_artifact(
        "nutrimouse_association_matrix", nutrimouse_association_matrix_factory
    )
    use.action(
        use.UsageAction(plugin_id="mfa", action_id="select_features_block_splsda"),
        use.UsageInputs(
            tables=tables,
            y=diet,
            keepx={"gene": "5,10,15", "lipid": "10,15"},
            tuned_ncomp=tuned_ncomp,
            design_matrix=design_matrix,
            folds=5,
            nrepeat=5,
            seed=42,
        ),
        use.UsageOutputNames(
            feature_selection="feature_selection_nutrimouse",
            visualization="feature_selection_report",
        ),
    )


def fit_block_splsda_nutrimouse(use):
    """Fits nutrimouse DIABLO with the independent R fixtures' settings."""
    use.comment(
        "Fit the nutrimouse diet outcome using the gene and lipid blocks bundled "
        "with mixOmics. Illustrative prebuilt artifacts supply two components "
        "(weighted BER, max.dist) and keepX counts of 5,5 for gene and 9,5 for "
        "lipid. Use the gene/lipid association matrix with integration weight "
        "0.9 and evaluate with 5-fold cross-validation and 10 repeats. Increase "
        "the number of folds and repeats for a real analysis."
    )
    use.comment("DOI: https://doi.org/10.1002/hep.21510")
    tables = use.init_artifact_collection(
        "nutrimouse_tables", nutrimouse_tables_factory
    )
    metadata = use.init_metadata("nutrimouse_metadata", nutrimouse_metadata_factory)
    diet = use.get_metadata_column("diet", "diet", metadata)
    tuned_components = use.init_artifact(
        "nutrimouse_tuned_ncomp", nutrimouse_tuned_ncomp_factory
    )
    feature_selection = use.init_artifact(
        "nutrimouse_fit_feature_selection", nutrimouse_fit_feature_selection_factory
    )
    design_matrix = use.init_artifact(
        "nutrimouse_association_matrix", nutrimouse_association_matrix_factory
    )
    use.action(
        use.UsageAction(plugin_id="mfa", action_id="fit_block_splsda"),
        use.UsageInputs(
            tables=tables,
            y=diet,
            tuned_components=tuned_components,
            feature_selection=feature_selection,
            design_matrix=design_matrix,
            scale=True,
            tol=1e-6,
            max_iter=100,
            near_zero_var=False,
            validation="Mfold",
            folds=5,
            nrepeat=10,
            signif_threshold=0.01,
            distance="max.dist",
            measure="BER",
            weighted=True,
            seed=42,
            threads=1,
        ),
        use.UsageOutputNames(pls_results="fit_nutrimouse"),
    )


def tune_components_block_splsda_nutrimouse(use):
    use.comment(
        "Use gene expression and lipid measurements from the mixOmics Nutrimouse "
        "dataset to classify 34 mice by diet, with group sizes of 8, 8, 6, 6, "
        "and 6. Evaluate up to two components using five repeats of five-fold "
        "cross-validation and a gene/lipid association weight of 0.9. The report "
        "shows weighted- and majority-vote error rates and the selected "
        "component counts. The numbers of folds and repeats are kept low for "
        "illustration. Increase both for a real analysis."
    )
    use.comment("DOI: https://doi.org/10.1002/hep.21510")
    tables = use.init_artifact_collection(
        "nutrimouse_tables", nutrimouse_tables_factory
    )
    metadata = use.init_metadata("nutrimouse_metadata", nutrimouse_metadata_factory)
    diet = use.get_metadata_column("diet", "diet", metadata)
    design_matrix = use.init_artifact(
        "nutrimouse_association_matrix", nutrimouse_association_matrix_factory
    )
    use.action(
        use.UsageAction(plugin_id="mfa", action_id="tune_components_block_splsda"),
        use.UsageInputs(
            tables=tables,
            y=diet,
            design_matrix=design_matrix,
            ncomp=2,
            folds=5,
            nrepeat=5,
            seed=42,
        ),
        use.UsageOutputNames(
            tune_components="tuned_components_nutrimouse",
            visualization="component_tuning_report",
        ),
    )
