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
    get_linkage_blocking_pairs,
    repartition_by_pair_key,
    set_default_shuffle_partitions,
)
from overture_matchers.places.matches import (
    build_linkage_match_results,
    build_match_results,
    select_accepted_pairs,
)
from overture_matchers.places.metrics import METRICS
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
from overture_matchers.places.selection import select_best_matches_and_fallout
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
    return SetupOutput(candidates, baseline)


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
    prepared: SetupOutput,
    model_jar: str,
    block_pairs: Callable[..., DataFrame],
    output_path: str | None = None,
    embeddings_cache_table: str | None = None,
    output_debug: bool = True,
) -> DataFrame:
    """Ship the model jar, block and score pairs, and return accepted pairs."""
    if output_debug and not output_path:
        raise ValueError("output_debug requires output_path")
    spark = prepared.candidates.sparkSession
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
    candidates_to_block = prepared.candidates.filter(F.col("base_ids").isNull()).drop(
        "base_ids"
    )
    blocked_pairs = io.checkpoint(
        block_pairs(
            candidates_to_block,
            prepared.baseline,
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
    accepted_pairs = select_accepted_pairs(
        scores, generate_history_pairs(prepared.candidates)
    )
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
        prepared,
        model_jar,
        get_blocking_pairs,
        output_path=output_path,
        embeddings_cache_table=embeddings_cache_table,
        output_debug=output_debug,
    )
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
    records, then ``composite_score``, then ascending ``base_id``), and keeps
    unmatched candidates as ``nomatch`` rows.
    """
    accepted_pairs = _score_and_accept_pairs(
        prepared,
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


def assign_ids(
    raw: RawInputs,
    prepared: SetupOutput,
    matched: MatchingOutput,
    provider: str,
    output_path: str,
) -> AssignIdsOutput:
    """Select the best match in each cluster and assign GERS IDs."""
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


def run(spark: SparkSession, config: RunConfig) -> None:
    """Run the places stages, skipping completed ones."""
    if FEATURE_TYPE not in config.input or FEATURE_TYPE not in config.baseline:
        raise ValueError(f"input and baseline need a {FEATURE_TYPE!r} entry")
    if config.model_jar is None:
        raise ValueError("places needs the modelJar param")
    # Set once for the whole job, so fresh and resumed runs plan stages alike.
    for key, value in SPATIAL_JOIN_CONF.items():
        spark.conf.set(key, value)
    set_default_shuffle_partitions(spark)
    raw = RawInputs(
        spark.read.parquet(*config.input[FEATURE_TYPE]),
        spark.read.parquet(*config.baseline[FEATURE_TYPE]),
    )
    prepared = run_stage(
        spark,
        config,
        FEATURE_TYPE,
        setup,
        raw,
        provider=config.provider,
        baseline_provider=config.baseline_provider,
        match_history=config.match_history,
        blocking_resolution=config.blocking_resolution or BLOCKING_RESOLUTION,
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
    assigned = run_stage(
        spark,
        config,
        FEATURE_TYPE,
        assign_ids,
        raw,
        prepared,
        matched,
        config.provider,
        output_path=config.output_path,
    )
    # Metrics reads the written outputs, so the selection caches are no longer needed.
    spark.catalog.clearCache()
    run_stage(
        spark,
        config,
        FEATURE_TYPE,
        metrics,
        raw,
        prepared,
        matched,
        assigned,
        config.provider,
        add_places_inputs=lambda shared: load_places_metric_inputs(
            spark, config, FEATURE_TYPE, shared
        ),
    )


class PlacesMatchingJob(SparkSedonaJob):
    """The four-stage place matching job."""

    def execute_job(self) -> None:
        """Run with the job params."""
        run(self.spark, RunConfig.for_run(self.spark, self.result.params))


if __name__ == "__main__":
    run_local(run, sys.argv[1])
