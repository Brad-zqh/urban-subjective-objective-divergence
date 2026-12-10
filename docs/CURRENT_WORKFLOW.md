# Current full analysis workflow

Analysis version: `video8_alignment_20261208`. The semantic video branch has 8 scores + 8 flags + support + coverage. All 8,440 native tract-years, 64 overlapping directions and 3 seeds retain their registered roles.

## Reading and running the source tree

Standalone `model.py`, `training.py`, `measurement.py`, `video.py`, `evaluation.py` and `equity.py` expose core numerical operators. The workspace preserves the broader study orchestration and source-specific schemas. Supply authorised external inputs and pinned assets before running a stage. Frozen study receipts contain original hashes; a parameterised reproduction must register its own paths/hashes and must not impersonate an original completed run.

Set `STUDY_WORKSPACE` to the absolute `workflow_workspace` directory, `PROJECT_ROOT` to the authorised project-data root, `RUNTIME_ROOT` to a local writable cache, and asset roots (`ASSET_CACHE`, `PUBLIC_ASSET_ROOT`, `EXTERNAL_ASSET_ROOT`) to your local installations. Some historical adapter strings and third-party interfaces require local configuration. These are identified as source artifacts, not certified end-to-end portable entry points.

## Scientific sequence

1. Preserve source identities, dates and duplicate families; extract scene/text/video evidence before linking to native tract-years.
2. Build fitting-only adverse ranks, paired M=(O+S)/2 and D=S−O, availability flags and controls. Exclude crossing source components separately in inner and outer designs.
3. Reconstruct the fixed local ridge reference; fit source gates, multimodal fusion, relation averages and bounded coefficient corrections on CUDA. Select recipes/epochs using inner outcomes only.
4. Cold-replay saved checkpoints before opening held outcomes; evaluate every direction/seed with RMSE, MAE, R² and bias.
5. Replay fixed models for integrated gradients, local coefficients, total D derivatives, feasible seven-quantile response profiles and half/zero graph-message tests.
6. Contrast all 13 community attributes using year-specific fitting ranks. Keep community association separate from individual susceptibility.
7. Recompute O/M/D under the seven physical targets, all three intensities and both regression references; retain S, context and fitted parameters. Summarize mean burden and absolute community-gap changes jointly.
8. Diagnose native-vintage spatial residuals and draw statistical figures from matching source tables.

## Source modules by stage

### measurement

- [`workflow_workspace/project/workstreams/RQ2_model/engineering_v210/build_unified_text_semantic_scores_v1.py`](../workflow_workspace/project/workstreams/RQ2_model/engineering_v210/build_unified_text_semantic_scores_v1.py)
- [`workflow_workspace/dimension_recovery_20261126/recover_traffic_2018.py`](../workflow_workspace/dimension_recovery_20261126/recover_traffic_2018.py)
- [`workflow_workspace/environment8_recovered_20261126/prepare_inputs.py`](../workflow_workspace/environment8_recovered_20261126/prepare_inputs.py)
- [`workflow_workspace/geo_reclassified_osd_same_year_20261118_r1/prepare_same_year.py`](../workflow_workspace/geo_reclassified_osd_same_year_20261118_r1/prepare_same_year.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/kernel_reference_operator.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/kernel_reference_operator.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/prepare_known_truth_simulation.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/prepare_known_truth_simulation.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/run_kernel_reference_series.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/run_kernel_reference_series.py)
- [`workflow_workspace/journal_quality_revision_20261124/environment_extension/prepare_objective_recovery_candidates_20261125.py`](../workflow_workspace/journal_quality_revision_20261124/environment_extension/prepare_objective_recovery_candidates_20261125.py)
- [`workflow_workspace/measurement_full_coverage_20261121/build_six_core_candidate.py`](../workflow_workspace/measurement_full_coverage_20261121/build_six_core_candidate.py)
- [`workflow_workspace/measurement_full_coverage_20261121/recover_source_group_measurements.py`](../workflow_workspace/measurement_full_coverage_20261121/recover_source_group_measurements.py)

### statistical_visualization

- [`workflow_workspace/author_visual_refinement_current/figure_code/benchmark.py`](../workflow_workspace/author_visual_refinement_current/figure_code/benchmark.py)
- [`workflow_workspace/author_visual_refinement_current/figure_code/draw_community.py`](../workflow_workspace/author_visual_refinement_current/figure_code/draw_community.py)
- [`workflow_workspace/author_visual_refinement_current/figure_code/fig3.py`](../workflow_workspace/author_visual_refinement_current/figure_code/fig3.py)
- [`workflow_workspace/author_visual_refinement_current/figure_code/fig4.py`](../workflow_workspace/author_visual_refinement_current/figure_code/fig4.py)
- [`workflow_workspace/author_visual_refinement_current/figure_code/layout_refinement.py`](../workflow_workspace/author_visual_refinement_current/figure_code/layout_refinement.py)
- [`workflow_workspace/author_visual_refinement_current/figure_code/low_memory_export.py`](../workflow_workspace/author_visual_refinement_current/figure_code/low_memory_export.py)
- [`workflow_workspace/author_visual_refinement_current/figure_code/planning.py`](../workflow_workspace/author_visual_refinement_current/figure_code/planning.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/author_dec1_bindings.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/author_dec1_bindings.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/author_readthrough_bindings.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/author_readthrough_bindings.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/build_catalog.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/build_catalog.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_annual_diagnostics.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_annual_diagnostics.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_benchmark.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_benchmark.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_benchmark_revised.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_benchmark_revised.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_calibration8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_calibration8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_community_equity8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_community_equity8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_configuration8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_configuration8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_discrepancy8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_discrepancy8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_graph_contrasts8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_graph_contrasts8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_graph_curves8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_graph_curves8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_graph_spatiotemporal8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_graph_spatiotemporal8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_importance_editorial5.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_importance_editorial5.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_measurement8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_measurement8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_measurement_maps8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_measurement_maps8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_numeric_importance_radial.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_numeric_importance_radial.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning_atlas_revised.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning_atlas_revised.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning_revised.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning_revised.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning_supplement8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_planning_supplement8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_prediction_atlases8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_prediction_atlases8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_prediction_atlases_revised.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_prediction_atlases_revised.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_rank_scenarios8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_rank_scenarios8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_residual8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_residual8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_spatial_aligned.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_spatial_aligned.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_spatial_interpretation8.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_spatial_interpretation8.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/draw_spatial_interpretation_revised.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/draw_spatial_interpretation_revised.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/editorial_common.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/editorial_common.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/layout_refinement.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/layout_refinement.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/legacy_adapter.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/legacy_adapter.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/map_norms.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/map_norms.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_benchmark_sources.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_benchmark_sources.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_measurement_data.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_measurement_data.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_plot_ports.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_plot_ports.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_postprocess_ports.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/prepare_postprocess_ports.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/render_author_revision.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/render_author_revision.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/render_independent.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/render_independent.py)
- [`workflow_workspace/environment8_recovered_20261126/figure_revision/run_remaining_plates.py`](../workflow_workspace/environment8_recovered_20261126/figure_revision/run_remaining_plates.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_annual_diagnostics_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_annual_diagnostics_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_benchmark_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_benchmark_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_calibration8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_calibration8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_coefficients_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_coefficients_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_community_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_community_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_configuration8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_configuration8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_fig3_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_fig3_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_fig4_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_fig4_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_graph_contrasts8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_graph_contrasts8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_graph_curves8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_graph_curves8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_graph_spatiotemporal8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_graph_spatiotemporal8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_planning_supplement8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_planning_supplement8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_planning_video8_adapted.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_planning_video8_adapted.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_rank_scenarios8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_rank_scenarios8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_si10_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_si10_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_si18_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_si18_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_si20_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_si20_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/draw_si21_video8.py`](../workflow_workspace/video8_alignment_20261208/figure_code/draw_si21_video8.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/editorial_common.py`](../workflow_workspace/video8_alignment_20261208/figure_code/editorial_common.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/figure3_layout_refinement.py`](../workflow_workspace/video8_alignment_20261208/figure_code/figure3_layout_refinement.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/layout_refinement.py`](../workflow_workspace/video8_alignment_20261208/figure_code/layout_refinement.py)
- [`workflow_workspace/video8_alignment_20261208/figure_code/map_norms.py`](../workflow_workspace/video8_alignment_20261208/figure_code/map_norms.py)

### multimodal_extraction

- [`workflow_workspace/citywalk996_frame_location_20261107_r1/export_citywalk_box_tracklets_20261110.py`](../workflow_workspace/citywalk996_frame_location_20261107_r1/export_citywalk_box_tracklets_20261110.py)
- [`workflow_workspace/citywalk996_frame_location_20261107_r1/run_a800_citywalk_depth_small_pilot_20261109.py`](../workflow_workspace/citywalk996_frame_location_20261107_r1/run_a800_citywalk_depth_small_pilot_20261109.py)
- [`workflow_workspace/citywalk996_frame_location_20261107_r1/run_cityscapes_frame_features.py`](../workflow_workspace/citywalk996_frame_location_20261107_r1/run_cityscapes_frame_features.py)
- [`workflow_workspace/citywalk996_frame_location_20261107_r1/run_citywalk_absa_ten_aspects.py`](../workflow_workspace/citywalk996_frame_location_20261107_r1/run_citywalk_absa_ten_aspects.py)
- [`workflow_workspace/citywalk996_frame_location_20261107_r1/run_citywalk_dynamic_yolo_q1.py`](../workflow_workspace/citywalk996_frame_location_20261107_r1/run_citywalk_dynamic_yolo_q1.py)
- [`workflow_workspace/citywalk996_frame_location_20261107_r1/run_citywalk_panns_audio_q1.py`](../workflow_workspace/citywalk996_frame_location_20261107_r1/run_citywalk_panns_audio_q1.py)

### text_and_speech

- [`workflow_workspace/citywalk_speech_20261020_r1/run_speech.py`](../workflow_workspace/citywalk_speech_20261020_r1/run_speech.py)
- [`workflow_workspace/citywalk_speech_valence_20261022_r1/run.py`](../workflow_workspace/citywalk_speech_valence_20261022_r1/run.py)
- [`workflow_workspace/core_attribute_valence_20261019_r1/run_core.py`](../workflow_workspace/core_attribute_valence_20261019_r1/run_core.py)
- [`workflow_workspace/google_longtext_20261022_r1/run.py`](../workflow_workspace/google_longtext_20261022_r1/run.py)
- [`workflow_workspace/reproducibility_20261020_r1/deterministic_inference.py`](../workflow_workspace/reproducibility_20261020_r1/deterministic_inference.py)
- [`workflow_workspace/social_fulltext_valence_20261022_r1/run.py`](../workflow_workspace/social_fulltext_valence_20261022_r1/run.py)
- [`workflow_workspace/subjective_ten_aspects_20261020_r1/run_measurement.py`](../workflow_workspace/subjective_ten_aspects_20261020_r1/run_measurement.py)
- [`workflow_workspace/valence_targeted_20261019_r1/run_targeted.py`](../workflow_workspace/valence_targeted_20261019_r1/run_targeted.py)

### model_and_analysis

- [`workflow_workspace/environment8_recovered_20261126/author_revision_20261127/compute_numeric_ig.py`](../workflow_workspace/environment8_recovered_20261126/author_revision_20261127/compute_numeric_ig.py)
- [`workflow_workspace/environment8_recovered_20261126/postprocess/infer8.py`](../workflow_workspace/environment8_recovered_20261126/postprocess/infer8.py)
- [`workflow_workspace/geo_reclassified_osd_same_year_20261118_r1/nonlinear_refinement/worker.py`](../workflow_workspace/geo_reclassified_osd_same_year_20261118_r1/nonlinear_refinement/worker.py)
- [`workflow_workspace/geo_reclassified_osd_same_year_20261118_r1/ridge_anchor_refinement/run_cuda.py`](../workflow_workspace/geo_reclassified_osd_same_year_20261118_r1/ridge_anchor_refinement/run_cuda.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/author_cuda_pilot.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/author_cuda_pilot.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/plot_completed_series.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/plot_completed_series.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/run_matched_series.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/run_matched_series.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/run_recovered_core_series.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/run_recovered_core_series.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/run_stable_registered_series.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/run_stable_registered_series.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/score_completed_series.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/score_completed_series.py)
- [`workflow_workspace/gnnwr_series_benchmark_20261121/verify_checkpoint_replay.py`](../workflow_workspace/gnnwr_series_benchmark_20261121/verify_checkpoint_replay.py)
- [`workflow_workspace/planning_extension_20261206/prepare_extension.py`](../workflow_workspace/planning_extension_20261206/prepare_extension.py)
- [`workflow_workspace/video8_alignment_20261208/aggregate_explanations.py`](../workflow_workspace/video8_alignment_20261208/aggregate_explanations.py)
- [`workflow_workspace/video8_alignment_20261208/aggregate_global_explanations.py`](../workflow_workspace/video8_alignment_20261208/aggregate_global_explanations.py)
- [`workflow_workspace/video8_alignment_20261208/aggregate_planning7.py`](../workflow_workspace/video8_alignment_20261208/aggregate_planning7.py)
- [`workflow_workspace/video8_alignment_20261208/prepare_common_planning.py`](../workflow_workspace/video8_alignment_20261208/prepare_common_planning.py)
- [`workflow_workspace/video8_alignment_20261208/prepare_video8.py`](../workflow_workspace/video8_alignment_20261208/prepare_video8.py)
- [`workflow_workspace/video8_alignment_20261208/replay_and_score.py`](../workflow_workspace/video8_alignment_20261208/replay_and_score.py)
- [`workflow_workspace/video8_alignment_20261208/replay_and_score_global.py`](../workflow_workspace/video8_alignment_20261208/replay_and_score_global.py)
- [`workflow_workspace/video8_alignment_20261208/replay_explanations.py`](../workflow_workspace/video8_alignment_20261208/replay_explanations.py)
- [`workflow_workspace/video8_alignment_20261208/replay_global_derived.py`](../workflow_workspace/video8_alignment_20261208/replay_global_derived.py)
- [`workflow_workspace/video8_alignment_20261208/replay_global_planning_only.py`](../workflow_workspace/video8_alignment_20261208/replay_global_planning_only.py)
- [`workflow_workspace/video8_alignment_20261208/replay_numeric_ig.py`](../workflow_workspace/video8_alignment_20261208/replay_numeric_ig.py)
- [`workflow_workspace/video8_alignment_20261208/replay_planning.py`](../workflow_workspace/video8_alignment_20261208/replay_planning.py)
- [`workflow_workspace/video8_alignment_20261208/run_global_video8.py`](../workflow_workspace/video8_alignment_20261208/run_global_video8.py)
- [`workflow_workspace/video8_alignment_20261208/run_matched_partition.py`](../workflow_workspace/video8_alignment_20261208/run_matched_partition.py)
- [`workflow_workspace/video8_alignment_20261208/run_matched_video8.py`](../workflow_workspace/video8_alignment_20261208/run_matched_video8.py)
- [`workflow_workspace/video8_alignment_20261208/run_new_residual.py`](../workflow_workspace/video8_alignment_20261208/run_new_residual.py)
- [`workflow_workspace/video8_alignment_20261208/run_video8.py`](../workflow_workspace/video8_alignment_20261208/run_video8.py)
- [`workflow_workspace/video8_alignment_20261208/score_all_cached_frames.py`](../workflow_workspace/video8_alignment_20261208/score_all_cached_frames.py)

### planning_and_diagnostics

- [`workflow_workspace/planning_extension_20261206/zero_intensity_correction/primary/run_corrected.py`](../workflow_workspace/planning_extension_20261206/zero_intensity_correction/primary/run_corrected.py)

## Verification boundary

Published core parity was checked on actual saved inputs/checkpoints. This update additionally parses every staged source and tests rank ties, missing support, metric tails and equity arithmetic. Full acquisition, inference, training and figure regeneration have not been rerun for this release. The original data-dependent checks remain separate receipts. Model availability or a source-code hash does not validate a subjective construct.

## Measurement-development methods

DeBERTa ABSA/NLI, Qwen3-VL image/context checks and Place Pulse pilots are retained with their development roles. Current paired S uses SigLIP2 text contrast; current video uses model-inferred frame appraisals. Dynamic YOLO, PANNs audio, depth and speech extraction are completed additional outputs, not hidden extra columns in the frozen video8 model.

## Additional scene and language measurement code

- [`workflow_workspace/citywalk996_frame_location_20261107_r1/run_a800_citywalk_native_ade20k_a1.py`](../workflow_workspace/citywalk996_frame_location_20261107_r1/run_a800_citywalk_native_ade20k_a1.py)
- [`workflow_workspace/valence_trial_20261018_r1/run_context_extension.py`](../workflow_workspace/valence_trial_20261018_r1/run_context_extension.py)
- [`workflow_workspace/valence_trial_20261018_r1/run_nli_trial.py`](../workflow_workspace/valence_trial_20261018_r1/run_nli_trial.py)
- [`workflow_workspace/valence_trial_20261018_r1/run_segformer_crosscheck.py`](../workflow_workspace/valence_trial_20261018_r1/run_segformer_crosscheck.py)
- [`workflow_workspace/valence_trial_20261018_r1/run_trial_models.py`](../workflow_workspace/valence_trial_20261018_r1/run_trial_models.py)
