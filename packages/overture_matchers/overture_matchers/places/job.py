# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Places matching job.

Run locally with ``python -m overture_matchers.places.job <params.json>``.
"""

from __future__ import annotations

import json
import os
import sys
from functools import partial
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlparse

from overture_spark.job import SparkSedonaJob
from pyspark import StorageLevel
from pyspark.sql import functions as F

from overture_matchers import ids
from overture_matchers.core import io
from overture_matchers.core.config import MatchingMode, RunConfig, rewrite_s3_to_s3a
from overture_matchers.core.libpostal import ship_libpostal_data_to_workers
from overture_matchers.core.local import run_local
from overture_matchers.core.stages import (
    AssignIdsOutput,
    CandidateClusterOutput,
    MatchingOutput,
    MetricsOutput,
    RawInputs,
    SetupOutput,
    run_stage,
)
from overture_matchers.metrics import (
    MetricInputs,
    build_metrics_dataframe,
    compute_metrics,
)
from overture_matchers.places.blocking import (
    SHUFFLE_PARTITIONS_CONF,
    SPATIAL_JOIN_CONF,
    get_blocking_pairs,
    get_candidate_baseline_blocking_pairs,
    get_candidate_candidate_blocking_pairs,
    get_linkage_blocking_pairs,
    repartition_by_pair_key,
    set_default_shuffle_partitions,
)
from overture_matchers.places.matches import (
    build_linkage_match_results,
    build_match_results,
    extract_accepted_pairs_from_matches,
    select_accepted_pairs,
)
from overture_matchers.places.metrics import CANDIDATE_ONLY_METRICS, METRICS
from overture_matchers.places.metrics.inputs import (
    PlacesMetricInputs,
    load_places_metric_inputs,
)
from overture_matchers.places.model import (
    BLOCKING_BOOSTER_RESOURCE,
    SCORING_BOOSTER_RESOURCE,
    UNIQUE_NAME_H3_BIN_GE2_RESOURCE,
    UNIQUE_NAME_H3_BIN_GE10_RESOURCE,
    PlacesModel,
    bind_margin_and_probability_udf,
    bind_match_probability_udf,
    bind_name_idf_udf,
    check_jar_booster_version,
    load_token_idf_lookups,
)
from overture_matchers.places.model_jar import CONFIG_RESOURCE, open_model_jar
from overture_matchers.places.prepare import (
    BLOCKING_RESOLUTION,
    add_base_ids,
    get_baseline_provider_column,
    prepare_baseline,
    prepare_candidates,
)
from overture_matchers.places.runtime import (
    bind_jvm_text_functions,
    bind_unique_name_h3_bin_udf,
    register_text_udfs,
    register_unique_name_h3_bin_udf,
)
from overture_matchers.places.scoring import (
    EMBEDDING_CACHE_FIELD_TYPE,
    EMBEDDING_CACHE_HASH,
    EMBEDDING_CACHE_VECTOR,
    PlacesPairScorer,
    score_pairs,
)
from overture_matchers.places.selection import (
    compose_fallout_with_candidate_cluster_map,
    select_best_matches_and_fallout,
    select_candidate_clusters_and_map,
    validate_candidate_cluster_map,
)
from overture_matchers.prematch import generate_history_pairs

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyspark.sql import DataFrame, SparkSession

FEATURE_TYPE = "place"
THEME = "places"


def setup(
    raw: RawInputs,
    provider: str,
    baseline_provider: str | None = None,
    match_history: bool = True,
    blocking_resolution: int = BLOCKING_RESOLUTION,
    prior_cc_candidates: DataFrame | None = None,
) -> SetupOutput:
    """Normalize candidates and baseline, and attach history matches if asked.

    Args:
        raw: Candidates and baseline as read.
        provider: Stamped on every candidate.
        baseline_provider: Provider for a baseline without a ``provider``
            column.
        match_history: Whether to fill ``base_ids`` from the baseline. Only
            setup reads this flag.
        blocking_resolution: Quadkey zoom for ``blocking_keys`` and ``signature``.
        prior_cc_candidates: Optional prepared ``candidates`` from a prior
            ``candidate_candidate`` run. Candidates dropped in that run are
            unioned in with a null ``base_ids`` column without re-running
            normalization.

    Returns:
        Candidates with ``base_ids``, and the baseline with ``active``.
    """
    spark = raw.candidates.sparkSession
    # This fails fast before shipping if the baseline has a `provider` column
    # and baseline_provider is set, or if it has neither.
    baseline_provider_column = get_baseline_provider_column(
        raw.baseline, baseline_provider
    )
    ship_libpostal_data_to_workers(spark)
    register_text_udfs(spark)
    text_functions = bind_jvm_text_functions()
    baseline = prepare_baseline(
        raw.baseline, baseline_provider_column, text_functions, blocking_resolution
    )
    if match_history:
        # The baseline feeds both the history join and the stage output.
        baseline = baseline.persist(StorageLevel.MEMORY_AND_DISK)
    candidates = add_base_ids(
        prepare_candidates(
            raw.candidates, provider, text_functions, blocking_resolution
        ),
        baseline,
        match_history,
    )
    if prior_cc_candidates is not None:
        dropped_candidates = prior_cc_candidates.join(
            candidates.select("id"), "id", "left_anti"
        ).withColumn("base_ids", F.lit(None).cast("array<string>"))
        candidates = candidates.unionByName(dropped_candidates)
    return SetupOutput(candidates, baseline)


def setup_candidates(
    raw_candidates: DataFrame,
    provider: str,
    blocking_resolution: int = BLOCKING_RESOLUTION,
) -> SetupOutput:
    """Normalize candidates for candidate-only matching and write an empty baseline."""
    spark = raw_candidates.sparkSession
    ship_libpostal_data_to_workers(spark)
    register_text_udfs(spark)
    text_functions = bind_jvm_text_functions()
    candidates = prepare_candidates(
        raw_candidates, provider, text_functions, blocking_resolution
    )
    empty_baseline = spark.createDataFrame(
        [], candidates.withColumn("active", F.lit(1)).schema
    )
    return SetupOutput(candidates, empty_baseline)


def get_jar_file_name(jar: str) -> str:
    """Return the file name Spark ships ``jar`` under, decoding only URIs."""
    parsed = urlparse(jar)
    path = unquote(parsed.path) if parsed.scheme else jar
    return os.path.basename(path)


def build_places_pair_scorer(config: dict, jar_name: str) -> PlacesPairScorer:
    """Build a ``PlacesPairScorer`` from the scoring config and shipped model jar."""
    return PlacesPairScorer.from_config(
        config,
        get_token_idf_lookups=partial(load_token_idf_lookups, jar_name),
        compute_unique_name_bin=bind_unique_name_h3_bin_udf(),
        predict_scores=bind_margin_and_probability_udf(
            jar_name, SCORING_BOOSTER_RESOURCE
        ),
    )


def load_embeddings_cache(
    spark: SparkSession, scorer: PlacesPairScorer, table_name: str | None
) -> DataFrame | None:
    """Load the embeddings cache table if ``scorer`` needs it, or return None.

    Raises:
        ValueError: If the scorer uses cosine features and ``table_name`` is None.
    """
    if not scorer.needs_embeddings:
        return None
    if table_name is None:
        raise ValueError(
            "the model's cosine features need the embeddingsCacheTable param"
        )
    return spark.table(table_name).select(
        EMBEDDING_CACHE_FIELD_TYPE,
        EMBEDDING_CACHE_HASH,
        EMBEDDING_CACHE_VECTOR,
    )


def _score_and_accept_pairs(
    candidates: DataFrame,
    baseline: DataFrame | None,
    model_jar: str,
    block_pairs: Callable[..., DataFrame],
    output_path: str | None = None,
    embeddings_cache_table: str | None = None,
    output_debug: bool = True,
) -> DataFrame:
    """Ship the model jar, block and score pairs, and return accepted pairs."""
    if output_debug and not output_path:
        raise ValueError("output_debug requires output_path")
    spark = candidates.sparkSession
    normalized_jar = rewrite_s3_to_s3a(model_jar)
    spark.sparkContext.addFile(normalized_jar)
    jar_name = get_jar_file_name(normalized_jar)
    with open_model_jar(spark, normalized_jar) as jar:
        model = PlacesModel.load_from_jar(jar)
        check_jar_booster_version(jar, SCORING_BOOSTER_RESOURCE)
        scorer = build_places_pair_scorer(
            json.loads(jar.read(CONFIG_RESOURCE)), jar_name
        )
        if scorer.needs_unique_name_bin:
            register_unique_name_h3_bin_udf(
                spark,
                jar.read(UNIQUE_NAME_H3_BIN_GE2_RESOURCE),
                jar.read(UNIQUE_NAME_H3_BIN_GE10_RESOURCE),
            )
    embeddings_cache = load_embeddings_cache(spark, scorer, embeddings_cache_table)
    has_history_column = "base_ids" in candidates.columns
    candidates_to_block = (
        candidates.filter(F.col("base_ids").isNull()).drop("base_ids")
        if has_history_column
        else candidates
    )
    blocked_pairs = io.checkpoint(
        block_pairs(
            candidates_to_block,
            baseline,
            model,
            bind_name_idf_udf(jar_name),
            bind_match_probability_udf(jar_name, BLOCKING_BOOSTER_RESOURCE),
        ),
        output_path,
        "blocking",
        FEATURE_TYPE,
    )
    scores = io.checkpoint(
        repartition_by_pair_key(
            score_pairs(blocked_pairs, scorer, embeddings_cache),
            int(spark.conf.get(SHUFFLE_PARTITIONS_CONF)),
        ),
        output_path,
        "scores",
        FEATURE_TYPE,
    )
    history_pairs = generate_history_pairs(candidates) if has_history_column else None
    accepted_pairs = select_accepted_pairs(scores, history_pairs)
    if output_debug:
        return io.checkpoint(
            accepted_pairs, output_path, "matches_validated", FEATURE_TYPE
        )
    # Match-row building and the NO_MATCH rows both read the accepted pairs.
    return accepted_pairs.persist(StorageLevel.MEMORY_AND_DISK)


def matching(
    prepared: SetupOutput,
    model_jar: str,
    output_path: str | None = None,
    embeddings_cache_table: str | None = None,
    output_debug: bool = True,
) -> MatchingOutput:
    """Generate candidate pairs, score them, and cluster the matches.

    Args:
        prepared: Output from the ``setup`` stage.
        model_jar: Path or URI to the ``places-matcher-model`` jar, shipped to
            Python workers for its boosters and sketches.
        output_path: Run directory where ``blocking`` and ``scores`` checkpoints
            are written.
        embeddings_cache_table: Table holding name and taxonomy embeddings.
            Loaded before blocking, and only when the model uses cosine features.
        output_debug: Whether ``output_path`` also receives the accepted
            pairs, as ``matches_validated``.

    Raises:
        ValueError: If ``output_debug`` is true and ``output_path`` is unset.
    """
    accepted_pairs = _score_and_accept_pairs(
        prepared.candidates,
        prepared.baseline,
        model_jar,
        get_blocking_pairs,
        output_path=output_path,
        embeddings_cache_table=embeddings_cache_table,
        output_debug=output_debug,
    )
    return MatchingOutput(build_match_results(accepted_pairs, prepared.candidates))


def match_candidate_candidate(
    prepared: SetupOutput,
    model_jar: str,
    output_path: str | None = None,
    embeddings_cache_table: str | None = None,
    output_debug: bool = True,
) -> MatchingOutput:
    """Pair candidates against each other, score them, and cluster matches."""
    ids.check_candidate_ids_are_unique(prepared.candidates)
    accepted_pairs = _score_and_accept_pairs(
        prepared.candidates,
        None,
        model_jar,
        lambda candidates, _baseline, model, idf, score: (
            get_candidate_candidate_blocking_pairs(candidates, model, idf, score)
        ),
        output_path=output_path,
        embeddings_cache_table=embeddings_cache_table,
        output_debug=output_debug,
    )
    return MatchingOutput(build_match_results(accepted_pairs, prepared.candidates))


def match_candidate_baseline(
    prepared: SetupOutput,
    model_jar: str,
    output_path: str | None = None,
    embeddings_cache_table: str | None = None,
    output_debug: bool = True,
    include_baseline_baseline: bool = False,
    prior_cc_cluster_map: DataFrame | None = None,
    prior_cc_matches: DataFrame | None = None,
) -> MatchingOutput:
    """Pair candidates against baseline (and optionally baseline against baseline) and cluster.

    When ``prior_cc_cluster_map`` and ``prior_cc_matches`` are supplied (via
    ``candidateCandidateRunPath``), only surviving candidates from the prior
    ``candidate_candidate`` run are blocked and scored against the baseline,
    while prior candidate-candidate match edges are unioned before clustering
    so ``matches`` contains unified clusters across all original candidates.
    """
    if (prior_cc_cluster_map is None) != (prior_cc_matches is None):
        raise ValueError(
            "prior_cc_cluster_map and prior_cc_matches must either both be set or both be None"
        )
    candidates_to_match = prepared.candidates
    if prior_cc_cluster_map is not None:
        surviving_ids = prior_cc_cluster_map.where(
            F.col("id") == F.col("selected_id")
        ).select("id")
        candidates_to_match = prepared.candidates.join(surviving_ids, "id", "left_semi")
    accepted_pairs = _score_and_accept_pairs(
        candidates_to_match,
        prepared.baseline,
        model_jar,
        partial(
            get_candidate_baseline_blocking_pairs,
            include_baseline_baseline=include_baseline_baseline,
        ),
        output_path=output_path,
        embeddings_cache_table=embeddings_cache_table,
        output_debug=output_debug,
    )
    if prior_cc_matches is not None:
        accepted_pairs = accepted_pairs.unionByName(
            extract_accepted_pairs_from_matches(prior_cc_matches)
        ).persist(StorageLevel.MEMORY_AND_DISK)
    return MatchingOutput(build_match_results(accepted_pairs, prepared.candidates))


def match_by_linkage(
    prepared: SetupOutput,
    model_jar: str,
    output_path: str | None = None,
    embeddings_cache_table: str | None = None,
    output_debug: bool = True,
) -> MatchingOutput:
    """Link candidates directly against the baseline, picking one best match each.

    Pairs candidates against the baseline without clustering, selects each
    candidate's highest-ranked baseline match (preferring active baseline
    records, then ``composite_score``, then descending ``base_id`` and
    ``base_provider``), and keeps unmatched candidates as ``nomatch`` rows.
    """
    ids.check_candidate_ids_are_unique(prepared.candidates)
    accepted_pairs = _score_and_accept_pairs(
        prepared.candidates,
        prepared.baseline,
        model_jar,
        get_linkage_blocking_pairs,
        output_path=output_path,
        embeddings_cache_table=embeddings_cache_table,
        output_debug=output_debug,
    )
    return MatchingOutput(
        build_linkage_match_results(
            accepted_pairs, prepared.candidates, prepared.baseline
        )
    )


def select_candidate_clusters(
    raw_candidates: DataFrame,
    matched: MatchingOutput,
) -> CandidateClusterOutput:
    """Select one surviving candidate per cluster without generating new IDs.

    Returns deduplicated raw candidates (preserving original schema and IDs)
    and the full mapping from every candidate ID to its cluster's selected ID.
    """
    ids.check_candidate_ids_are_unique(raw_candidates)
    selected_ids, candidate_cluster_map = select_candidate_clusters_and_map(
        matched.matches
    )
    deduplicated = raw_candidates.join(selected_ids, "id", "left_semi")
    return CandidateClusterOutput(deduplicated, candidate_cluster_map)


def assign_ids(
    raw: RawInputs,
    prepared: SetupOutput,
    matched: MatchingOutput,
    provider: str,
    output_path: str,
    candidate_cluster_map: DataFrame | None = None,
) -> AssignIdsOutput:
    """Select the best match in each cluster and assign GERS IDs."""
    if candidate_cluster_map is not None:
        validate_candidate_cluster_map(candidate_cluster_map, raw.candidates)
    selected_matches, fallout = select_best_matches_and_fallout(
        matched.matches, prepared.baseline
    )
    final = ids.assign_ids(
        raw.candidates,
        selected_matches,
        provider,
        FEATURE_TYPE,
        output_path,
    )
    if candidate_cluster_map is not None:
        fallout = compose_fallout_with_candidate_cluster_map(
            selected_matches, fallout, candidate_cluster_map
        )
    return AssignIdsOutput(final, fallout)


def metrics(
    raw: RawInputs,
    prepared: SetupOutput,
    matched: MatchingOutput,
    assigned: AssignIdsOutput,
    provider: str,
    add_places_inputs: Callable[
        [MetricInputs], PlacesMetricInputs
    ] = PlacesMetricInputs.from_shared_inputs,
) -> MetricsOutput:
    """Count matches and churn.

    ``add_places_inputs`` adds the optional inputs that this run has. It is called
    only when the stage runs.
    """
    shared = MetricInputs(
        raw.candidates,
        raw.baseline,
        prepared.candidates,
        prepared.baseline,
        matched.matches,
        assigned.final,
        provider,
    )
    rows = compute_metrics(add_places_inputs(shared), METRICS)
    spark = raw.candidates.sparkSession
    return MetricsOutput(
        build_metrics_dataframe(spark, rows, THEME, FEATURE_TYPE, provider)
    )


def metrics_candidate_candidate(
    raw_candidates: DataFrame,
    prepared: SetupOutput,
    matched: MatchingOutput,
    clustered: CandidateClusterOutput,
    provider: str,
    add_places_inputs: Callable[
        [MetricInputs], PlacesMetricInputs
    ] = PlacesMetricInputs.from_shared_inputs,
) -> MetricsOutput:
    """Count candidate-only matches, clusters, blocking, and score metrics."""
    shared = MetricInputs(
        raw_candidates,
        None,
        prepared.candidates,
        None,
        matched.matches,
        clustered.final,
        provider,
    )
    rows = compute_metrics(add_places_inputs(shared), CANDIDATE_ONLY_METRICS)
    spark = raw_candidates.sparkSession
    return MetricsOutput(
        build_metrics_dataframe(spark, rows, THEME, FEATURE_TYPE, provider)
    )


def run(spark: SparkSession, config: RunConfig) -> None:
    """Run the places stages, skipping completed ones."""
    if config.mode == MatchingMode.CANDIDATE_CANDIDATE:
        if FEATURE_TYPE not in config.input:
            raise ValueError(f"input needs a {FEATURE_TYPE!r} entry")
    elif (
        FEATURE_TYPE not in config.input
        or config.baseline is None
        or FEATURE_TYPE not in config.baseline
    ):
        raise ValueError(f"input and baseline need a {FEATURE_TYPE!r} entry")
    if config.model_jar is None:
        raise ValueError("places needs the modelJar param")
    if (
        config.candidate_cluster_map is not None
        and FEATURE_TYPE not in config.candidate_cluster_map
    ):
        raise ValueError(f"candidateClusterMap needs a {FEATURE_TYPE!r} entry")
    # Set once for the whole job, so fresh and resumed runs plan stages alike.
    for key, value in SPATIAL_JOIN_CONF.items():
        spark.conf.set(key, value)
    set_default_shuffle_partitions(spark)

    if config.mode == MatchingMode.CANDIDATE_CANDIDATE:
        raw_candidates = spark.read.parquet(*config.input[FEATURE_TYPE])
        prepared_candidates = run_stage(
            spark,
            config,
            FEATURE_TYPE,
            setup_candidates,
            raw_candidates,
            provider=config.provider,
            blocking_resolution=config.blocking_resolution or BLOCKING_RESOLUTION,
        )
        matched = run_stage(
            spark,
            config,
            FEATURE_TYPE,
            match_candidate_candidate,
            prepared_candidates,
            model_jar=config.model_jar,
            output_path=config.output_path,
            embeddings_cache_table=config.embeddings_cache_table,
            output_debug=config.output_debug,
        )
        clustered = run_stage(
            spark,
            config,
            FEATURE_TYPE,
            select_candidate_clusters,
            raw_candidates,
            matched,
        )
        spark.catalog.clearCache()
        run_stage(
            spark,
            config,
            FEATURE_TYPE,
            metrics_candidate_candidate,
            raw_candidates,
            prepared_candidates,
            matched,
            clustered,
            config.provider,
            add_places_inputs=lambda shared: load_places_metric_inputs(
                spark, config, FEATURE_TYPE, shared
            ),
        )
        return

    raw = RawInputs(
        spark.read.parquet(*config.input[FEATURE_TYPE]),
        spark.read.parquet(*config.baseline[FEATURE_TYPE]),
    )
    prior_cc_candidates: DataFrame | None = None
    prior_cc_matches: DataFrame | None = None
    if config.candidate_candidate_run_path is not None:
        cc_run_path = config.candidate_candidate_run_path
        candidate_cluster_map = io.read_output(
            spark, cc_run_path, "candidate_cluster_map", FEATURE_TYPE
        )
        prior_cc_candidates = io.read_output(
            spark, cc_run_path, "candidates", FEATURE_TYPE
        )
        prior_cc_matches = io.read_output(spark, cc_run_path, "matches", FEATURE_TYPE)
    elif config.candidate_cluster_map is not None:
        candidate_cluster_map = spark.read.parquet(
            *config.candidate_cluster_map[FEATURE_TYPE]
        )
    else:
        candidate_cluster_map = None
    if candidate_cluster_map is not None and not io.stage_is_done(
        spark, config.output_path, "setup", FEATURE_TYPE
    ):
        validate_candidate_cluster_map(candidate_cluster_map, raw.candidates)
    setup_kwargs: dict[str, object] = {
        "provider": config.provider,
        "baseline_provider": config.baseline_provider,
        "match_history": config.match_history,
        "blocking_resolution": config.blocking_resolution or BLOCKING_RESOLUTION,
    }
    if prior_cc_candidates is not None:
        setup_kwargs["prior_cc_candidates"] = prior_cc_candidates
    prepared = run_stage(
        spark,
        config,
        FEATURE_TYPE,
        setup,
        raw,
        **setup_kwargs,
    )
    if config.mode == MatchingMode.LINKAGE:
        run_stage(
            spark,
            config,
            FEATURE_TYPE,
            match_by_linkage,
            prepared,
            model_jar=config.model_jar,
            output_path=config.output_path,
            embeddings_cache_table=config.embeddings_cache_table,
            output_debug=config.output_debug,
        )
        return
    if config.mode == MatchingMode.CANDIDATE_BASELINE:
        cb_match_kwargs: dict[str, object] = {
            "model_jar": config.model_jar,
            "output_path": config.output_path,
            "embeddings_cache_table": config.embeddings_cache_table,
            "output_debug": config.output_debug,
            "include_baseline_baseline": config.include_baseline_baseline,
        }
        if prior_cc_matches is not None:
            cb_match_kwargs["prior_cc_cluster_map"] = candidate_cluster_map
            cb_match_kwargs["prior_cc_matches"] = prior_cc_matches
        matched = run_stage(
            spark,
            config,
            FEATURE_TYPE,
            match_candidate_baseline,
            prepared,
            **cb_match_kwargs,
        )
    else:
        matched = run_stage(
            spark,
            config,
            FEATURE_TYPE,
            matching,
            prepared,
            model_jar=config.model_jar,
            output_path=config.output_path,
            embeddings_cache_table=config.embeddings_cache_table,
            output_debug=config.output_debug,
        )
    assign_ids_kwargs: dict[str, object] = {"output_path": config.output_path}
    if candidate_cluster_map is not None:
        assign_ids_kwargs["candidate_cluster_map"] = candidate_cluster_map
    assigned = run_stage(
        spark,
        config,
        FEATURE_TYPE,
        assign_ids,
        raw,
        prepared,
        matched,
        config.provider,
        **assign_ids_kwargs,
    )
    # Metrics reads the written outputs, so the selection caches are no longer needed.
    spark.catalog.clearCache()
    metrics_raw = (
        RawInputs(prepared.candidates, raw.baseline)
        if config.candidate_candidate_run_path is not None
        else raw
    )
    run_stage(
        spark,
        config,
        FEATURE_TYPE,
        metrics,
        metrics_raw,
        prepared,
        matched,
        assigned,
        config.provider,
        add_places_inputs=lambda shared: load_places_metric_inputs(
            spark, config, FEATURE_TYPE, shared
        ),
    )


class PlacesMatchingJob(SparkSedonaJob):
    """The place matching job."""

    def execute_job(self) -> None:
        """Run with the job params."""
        run(self.spark, RunConfig.for_run(self.spark, self.result.params))


if __name__ == "__main__":
    run_local(run, sys.argv[1])
