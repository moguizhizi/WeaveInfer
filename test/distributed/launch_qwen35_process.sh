#!/usr/bin/env bash
# 仅调用已有构建产物，在独立目录中保存进程、命令、报告和最终退出状态。
set -euo pipefail
root=${WEAVEINFER_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "$root"
name=qwen35_tp1
runner=run_qwen35_process.py
if [[ ${1:-} == --control-only ]]; then
    shift
    name=executor_contract
    runner=run_executor_contract.py
elif [[ ${1:-} == --prefix-only ]]; then
    shift
    name=qwen35_prefix
    runner=run_qwen35_prefix.py
elif [[ ${1:-} == --tp-retry-only ]]; then
    shift
    name=qwen35_tp_retry
    runner=run_qwen35_tp_retry.py
elif [[ ${1:-} == --tp-eviction-only ]]; then
    shift
    name=qwen35_tp_eviction
    runner=run_qwen35_tp_eviction.py
elif [[ ${1:-} == --tp-prefix-only ]]; then
    shift
    name=qwen35_tp_prefix
    runner=run_qwen35_tp_prefix.py
elif [[ ${1:-} == --tp-session-only ]]; then
    shift
    name=qwen35_tp_session
    runner=run_qwen35_tp_session.py
elif [[ ${1:-} == --tp-generate-only ]]; then
    shift
    name=qwen35_tp_generate
    runner=run_qwen35_tp_generate.py
elif [[ ${1:-} == --model-group-only ]]; then
    shift
    name=qwen35_group
    runner=run_qwen35_group.py
elif [[ ${1:-} == --warmup-slots-only ]]; then
    shift
    name=warmup_slots
    runner=run_warmup_slots.py
elif [[ ${1:-} == --replica-control-only ]]; then
    shift
    name=replica_control
    runner=run_replica_control.py
elif [[ ${1:-} == --release-stream-only ]]; then
    shift
    name=release_stream
    runner=run_release_stream.py
elif [[ ${1:-} == --release-batch-only ]]; then
    shift
    name=release_batch
    runner=run_release_batch.py
elif [[ ${1:-} == --release-progress-only ]]; then
    shift
    name=release_progress
    runner=run_release_progress.py
elif [[ ${1:-} == --request-delivery-only ]]; then
    shift
    name=request_delivery
    runner=run_request_delivery.py
elif [[ ${1:-} == --release-history-only ]]; then
    shift
    name=release_history
    runner=run_release_history.py
elif [[ ${1:-} == --control-retry-only ]]; then
    shift
    name=control_retry
    runner=run_control_retry.py
elif [[ ${1:-} == --forward-completion-only ]]; then
    shift
    name=forward_completion
    runner=run_forward_completion.py
elif [[ ${1:-} == --executor-pending-only ]]; then
    shift
    name=executor_pending
    runner=run_executor_pending.py
elif [[ ${1:-} == --cache-release-only ]]; then
    shift
    name=cache_release
    runner=run_cache_release.py
elif [[ ${1:-} == --model-lifetime-only ]]; then
    shift
    name=model_lifetime
    runner=run_model_lifetime.py
elif [[ ${1:-} == --page-ownership-only ]]; then
    shift
    name=page_ownership
    runner=run_page_ownership.py
elif [[ ${1:-} == --request-references-only ]]; then
    shift
    name=request_references
    runner=run_request_references.py
elif [[ ${1:-} == --tier-reentry-only ]]; then
    shift
    name=tier_reentry
    runner=run_tier_reentry.py
elif [[ ${1:-} == --prefix-budget-only ]]; then
    shift
    name=prefix_budget
    runner=run_prefix_budget.py
elif [[ ${1:-} == --kv-pool-geometry-only ]]; then
    shift
    name=kv_pool_geometry
    runner=run_kv_pool_geometry.py
elif [[ ${1:-} == --kv-pool-report-only ]]; then
    shift
    name=kv_pool_report
    runner=run_kv_pool_report.py
elif [[ ${1:-} == --capacity-recheck-only ]]; then
    shift
    name=capacity_recheck
    runner=run_capacity_recheck.py
elif [[ ${1:-} == --kv-independent-only ]]; then
    shift
    name=kv_independent
    runner=run_kv_independent.py
elif [[ ${1:-} == --kv-demand-only ]]; then
    shift
    name=kv_demand
    runner=run_kv_demand.py
elif [[ ${1:-} == --kv-inventory-only ]]; then
    shift
    name=kv_inventory
    runner=run_kv_inventory.py
elif [[ ${1:-} == --kv-safe-only ]]; then
    shift
    name=kv_safe
    runner=run_kv_safe.py
elif [[ ${1:-} == --kv-release-waiting-only ]]; then
    shift
    name=kv_release_waiting
    runner=run_kv_release_waiting.py
elif [[ ${1:-} == --kv-release-only ]]; then
    shift
    name=kv_release
    runner=run_kv_release.py
elif [[ ${1:-} == --tp-cancel-only ]]; then
    shift
    name=tp_cancel
    runner=run_tp_cancel.py
elif [[ ${1:-} == --batch-isolation-only ]]; then
    shift
    name=batch_isolation
    runner=run_batch_isolation.py
elif [[ ${1:-} == --query-release-only ]]; then
    shift
    name=query_release
    runner=run_query_release.py
elif [[ ${1:-} == --batch-heartbeat-only ]]; then
    shift
    name=batch_heartbeat
    runner=run_batch_heartbeat.py
elif [[ ${1:-} == --batch-peer-only ]]; then
    shift
    name=batch_peer
    runner=run_batch_peer.py
elif [[ ${1:-} == --worker-graph-only ]]; then
    shift
    name=worker_graph
    runner=run_worker_graph.py
elif [[ ${1:-} == --mtp-graph-plan-only ]]; then
    shift
    name=mtp_graph_plan
    runner=run_mtp_graph_plan.py
elif [[ ${1:-} == --decode-graph-plan-only ]]; then
    shift
    name=decode_graph_plan
    runner=run_decode_graph_plan.py
elif [[ ${1:-} == --qwen35-graph-only ]]; then
    shift
    name=qwen35_graph
    runner=run_qwen35_graph.py
elif [[ ${1:-} == --qwen35-tp-graph-only ]]; then
    shift
    name=qwen35_tp_graph
    runner=run_qwen35_tp_graph.py
elif [[ ${1:-} == --qwen35-tp-graph-fallback-only ]]; then
    shift
    name=qwen35_tp_graph_fallback
    runner=run_qwen35_tp_graph_fallback.py
elif [[ ${1:-} == --qwen35-tp-graph-peer-only ]]; then
    shift
    name=qwen35_tp_graph_peer
    runner=run_qwen35_tp_graph_peer.py
elif [[ ${1:-} == --qwen35-tp-graph-sum-only ]]; then
    shift
    name=qwen35_tp_graph_sum
    runner=run_qwen35_tp_graph_sum.py
elif [[ ${1:-} == --qwen35-batch-graph-only ]]; then
    shift
    name=qwen35_batch_graph
    runner=run_qwen35_batch_graph.py
elif [[ ${1:-} == --qwen35-graph-padding-only ]]; then
    shift
    name=qwen35_graph_padding
    runner=run_qwen35_graph_padding.py
elif [[ ${1:-} == --qwen35-tp-graph-padding-only ]]; then
    shift
    name=qwen35_tp_graph_padding
    runner=run_qwen35_tp_graph_padding.py
elif [[ ${1:-} == --qwen35-graph-entry-only ]]; then
    shift
    name=qwen35_graph_entry
    runner=run_qwen35_graph_entry.py
elif [[ ${1:-} == --qwen35-tp-graph-entry-only ]]; then
    shift
    name=qwen35_tp_graph_entry
    runner=run_qwen35_tp_graph_entry.py
elif [[ ${1:-} == --mtp-capability-only ]]; then
    shift
    name=mtp_capability
    runner=run_mtp_capability.py
elif [[ ${1:-} == --mtp-plan-only ]]; then
    shift
    name=mtp_plan
    runner=run_mtp_plan.py
elif [[ ${1:-} == --mtp-stop-only ]]; then
    shift
    name=mtp_stop
    runner=run_mtp_stop.py
elif [[ ${1:-} == --mtp-batch-graph-only ]]; then
    shift
    name=mtp_batch_graph
    runner=run_mtp_batch_graph.py
elif [[ ${1:-} == --mtp-memory-only ]]; then
    shift
    name=mtp_memory
    runner=run_mtp_memory.py
elif [[ ${1:-} == --mtp-graph-only ]]; then
    shift
    name=mtp_graph
    runner=run_mtp_graph.py
elif [[ ${1:-} == --mtp-tp-only ]]; then
    shift
    name=mtp_tp
    runner=run_mtp_tp.py
elif [[ ${1:-} == --mtp-cache-only ]]; then
    shift
    name=mtp_cache
    runner=run_mtp_cache.py
elif [[ ${1:-} == --mtp-random-only ]]; then
    shift
    name=mtp_random
    runner=run_mtp_random.py
elif [[ ${1:-} == --mtp-process-only ]]; then
    shift
    name=mtp_process
    runner=run_mtp_process.py
elif [[ ${1:-} == --mtp-output-only ]]; then
    shift
    name=mtp_output
    runner=run_mtp_output.py
elif [[ ${1:-} == --mtp-scores-only ]]; then
    shift
    name=mtp_scores
    runner=run_mtp_scores.py
elif [[ ${1:-} == --mtp-rounds-only ]]; then
    shift
    name=mtp_rounds
    runner=run_mtp_rounds.py
elif [[ ${1:-} == --mtp-budget-only ]]; then
    shift
    name=mtp_budget
    runner=run_mtp_budget.py
elif [[ ${1:-} == --mtp-weights-only ]]; then
    shift
    name=mtp_weights
    runner=run_mtp_weights.py
elif [[ ${1:-} == --tp-reply-pressure-only ]]; then
    shift
    name=tp_reply_pressure
    runner=run_tp_reply_pressure.py
elif [[ ${1:-} == --tp-window-only ]]; then
    shift
    name=tp_window
    runner=run_tp_window.py
elif [[ ${1:-} == --replica-schedule-only ]]; then
    shift
    name=replica_schedule
    runner=run_replica_schedule.py
elif [[ ${1:-} == --disk-prefix-only ]]; then
    shift
    name=disk_prefix
    runner=run_disk_prefix.py
elif [[ ${1:-} == --decode-rejection-only ]]; then
    shift
    name=decode_rejection
    runner=run_decode_rejection.py
elif [[ ${1:-} == --history-rejection-only ]]; then
    shift
    name=history_rejection
    runner=run_history_rejection.py
elif [[ ${1:-} == --input-rejection-only ]]; then
    shift
    name=input_rejection
    runner=run_input_rejection.py
elif [[ ${1:-} == --prefix-participation-only ]]; then
    shift
    name=prefix_participation
    runner=run_prefix_participation.py
elif [[ ${1:-} == --begin-partial-only ]]; then
    shift
    name=begin_partial
    runner=run_begin_partial.py
elif [[ ${1:-} == --begin-allocation-only ]]; then
    shift
    name=begin_allocation
    runner=run_begin_allocation.py
elif [[ ${1:-} == --begin-rejection-only ]]; then
    shift
    name=begin_rejection
    runner=run_begin_rejection.py
elif [[ ${1:-} == --executor-failure-only ]]; then
    shift
    name=executor_failure
    runner=run_executor_failure.py
elif [[ ${1:-} == --batch-plan-only ]]; then
    shift
    name=batch_plan
    runner=run_batch_plan.py
elif [[ ${1:-} == --group-replies-only ]]; then
    shift
    name=group_replies
    runner=run_group_replies.py
elif [[ ${1:-} == --sample-failure-only ]]; then
    shift
    name=sample_failure
    runner=run_sample_failure.py
elif [[ ${1:-} == --sampling-comparison-only ]]; then
    shift
    name=sampling_comparison
    runner=run_sampling_perf.py
    set -- --compare "$@"
elif [[ ${1:-} == --sampling-perf-only ]]; then
    shift
    name=sampling_perf
    runner=run_sampling_perf.py
elif [[ ${1:-} == --tp-sampling-reference-only ]]; then
    shift
    name=tp_sampling_reference
    runner=run_tp_sampling_reference.py
elif [[ ${1:-} == --sampling-agreement-only ]]; then
    shift
    name=sampling_agreement
    runner=run_sampling_agreement.py
elif [[ ${1:-} == --sampling-traffic-only ]]; then
    shift
    name=sampling_traffic
    runner=run_sampling_traffic.py
elif [[ ${1:-} == --sampling-group-only ]]; then
    shift
    name=sampling_group
    runner=run_sampling_group.py
elif [[ ${1:-} == --logits-only ]]; then
    shift
    name=vocabulary_logits
    runner=run_vocabulary_logits.py
elif [[ ${1:-} == --lm-head-only ]]; then
    shift
    name=lm_head
    runner=run_lm_head.py
elif [[ ${1:-} == --projection-only ]]; then
    shift
    name=qwen35_projection
    runner=run_qwen35_projection.py
elif [[ ${1:-} == --embedding-only ]]; then
    shift
    name=vocabulary_embedding
    runner=run_vocabulary_embedding.py
elif [[ ${1:-} == --device-sampling-only ]]; then
    shift
    name=device_sampling
    runner=run_device_sampling.py
elif [[ ${1:-} == --sampling-protocol-only ]]; then
    shift
    name=sampling_protocol
    runner=run_sampling_protocol.py
elif [[ ${1:-} == --sampling-penalty-only ]]; then
    shift
    name=sampling_penalty
    runner=run_sampling_penalty.py
elif [[ ${1:-} == --sampling-only ]]; then
    shift
    name=process_sampling
    runner=run_process_sampling.py
elif [[ ${1:-} == --lifecycle-only ]]; then
    shift
    name=request_lifecycle
    runner=run_request_lifecycle.py
elif [[ ${1:-} == --entry-only ]]; then
    shift
    name=qwen35_entry
    runner=run_qwen35_entry.py
elif [[ ${1:-} == --shared-prefix-only ]]; then
    shift
    name=qwen35_shared_prefix
    runner=run_qwen35_shared_prefix.py
elif [[ ${1:-} == --peer-only ]]; then
    shift
    name=qwen35_peer
    runner=run_qwen35_peer.py
elif [[ ${1:-} == --ahead-only ]]; then
    shift
    name=generation_ahead
    runner=run_generation_ahead.py
elif [[ ${1:-} == --ahead-stop-only ]]; then
    shift
    name=generation_stops
    runner=run_generation_stops.py
elif [[ ${1:-} == --cancel-receipt-only ]]; then
    shift
    name=generation_cancel
    runner=run_generation_cancel.py
elif [[ ${1:-} == --ahead-late-only ]]; then
    shift
    name=generation_late
    runner=run_generation_late.py
elif [[ ${1:-} == --tp-decode-mapping-only ]]; then
    shift
    name=tp_decode_mapping
    runner=run_tp_decode_mapping.py
elif [[ ${1:-} == --decode-mapping-only ]]; then
    shift
    name=qwen35_decode_mapping
    runner=run_decode_mapping.py
elif [[ ${1:-} == --batch-only ]]; then
    shift
    name=qwen35_batch
    runner=run_qwen35_batch.py
elif [[ ${1:-} == --release-only ]]; then
    shift
    name=qwen35_release
    runner=run_qwen35_release.py
elif [[ ${1:-} == --cache-failure-only ]]; then
    shift
    name=qwen35_cache_failure
    runner=run_qwen35_cache_failure.py
elif [[ ${1:-} == --counts-only ]]; then
    shift
    name=qwen35_counts
    runner=run_qwen35_counts.py
elif [[ ${1:-} == --progress-only ]]; then
    shift
    name=qwen35_progress
    runner=run_qwen35_progress.py
elif [[ ${1:-} == --continuation-timeline-only ]]; then
    shift
    name=continuation_timeline
    runner=run_continuation_timeline.py
elif [[ ${1:-} == --continuation-perf-only ]]; then
    shift
    name=continuation_perf
    runner=run_continuation_perf.py
elif [[ ${1:-} == --round-budget-only ]]; then
    shift
    name=generation_budget
    runner=run_generation_budget.py
elif [[ ${1:-} == --policy-only ]]; then
    shift
    name=admission_policy
    runner=run_admission_policy.py
elif [[ ${1:-} == --qwen2-moe-batch-only ]]; then
    shift
    name=qwen2_moe_batch
    runner=run_qwen2_moe_batch.py
elif [[ ${1:-} == --qwen3-batch-only ]]; then
    shift
    name=qwen3_batch
    runner=run_qwen3_batch.py
elif [[ ${1:-} == --rounds-only ]]; then
    shift
    name=generation_rounds
    runner=run_generation_rounds.py
elif [[ ${1:-} == --kv-admission-only ]]; then
    shift
    name=kv_admission
    runner=run_kv_admission.py
elif [[ ${1:-} == --kv-residency-only ]]; then
    shift
    name=kv_residency
    runner=run_kv_residency.py
elif [[ ${1:-} == --http-admission-only ]]; then
    shift
    name=http_admission
    runner=run_http_admission.py
elif [[ ${1:-} == --http-cancellation-only ]]; then
    shift
    name=http_cancellation
    runner=run_http_cancellation.py
elif [[ ${1:-} == --dp-presubmit-only ]]; then
    shift
    name=dp_presubmit
    runner=run_dp_presubmit.py
elif [[ ${1:-} == --dp-identity-only ]]; then
    shift
    name=dp_identity
    runner=run_dp_identity.py
elif [[ ${1:-} == --dp-isolation-only ]]; then
    shift
    name=dp_isolation
    runner=run_dp_isolation.py
elif [[ ${1:-} == --dp-recovery-only ]]; then
    shift
    name=dp_recovery
    runner=run_dp_recovery.py
elif [[ ${1:-} == --resident-load-only ]]; then
    shift
    name=resident_load
    runner=run_resident_load.py
elif [[ ${1:-} == --qwen35-dp-only ]]; then
    shift
    name=qwen35_dp
    runner=run_qwen35_dp.py
elif [[ ${1:-} == --qwen35-dp-batch-only ]]; then
    shift
    name=qwen35_dp_batch
    runner=run_qwen35_dp_batch.py
elif [[ ${1:-} == --inflight-recovery-only ]]; then
    shift
    name=inflight_recovery
    runner=run_inflight_recovery.py
elif [[ ${1:-} == --recovery-failure-only ]]; then
    shift
    name=recovery_failure
    runner=run_recovery_failure.py
elif [[ ${1:-} == --worker-recovery-only ]]; then
    shift
    name=worker_recovery
    runner=run_worker_recovery.py
elif [[ ${1:-} == --qwen35-dp-native-only ]]; then
    shift
    name=qwen35_dp_native
    runner=run_qwen35_dp_native.py
elif [[ ${1:-} == --kv-progress-only ]]; then
    shift
    name=kv_progress
    runner=run_kv_progress.py
elif [[ ${1:-} == --tp-preemption-only ]]; then
    shift
    name=tp_preemption
    runner=run_tp_preemption.py
elif [[ ${1:-} == --kv-reload-room-only ]]; then
    shift
    name=kv_reload_room
    runner=run_kv_reload_room.py
elif [[ ${1:-} == --kv-room-only ]]; then
    shift
    name=kv_room
    runner=run_kv_room.py
elif [[ ${1:-} == --family-features-only ]]; then
    shift
    name=family_features
    runner=run_family_features.py
elif [[ ${1:-} == --model-features-only ]]; then
    shift
    name=model_features
    runner=run_model_features.py
elif [[ ${1:-} == --host-rollback-only ]]; then
    shift
    name=host_rollback
    runner=run_host_rollback.py
elif [[ ${1:-} == --host-prefix-only ]]; then
    shift
    name=host_prefix
    runner=run_host_prefix.py
elif [[ ${1:-} == --tp-kv-pressure-only ]]; then
    shift
    name=tp_kv_pressure
    runner=run_tp_kv_pressure.py
elif [[ ${1:-} == --prefill-limits-only ]]; then
    shift
    name=prefill_limits
    runner=run_prefill_limits.py
elif [[ ${1:-} == --kv-prefill-only ]]; then
    shift
    name=kv_prefill
    runner=run_kv_prefill.py
elif [[ ${1:-} == --tp-retry-batch-only ]]; then
    shift
    name=tp_retry_batch
    runner=run_tp_retry_batch.py
elif [[ ${1:-} == --tp-recompute-only ]]; then
    shift
    name=tp_recompute
    runner=run_tp_recompute.py
elif [[ ${1:-} == --deadline-only ]]; then
    shift
    name=request_deadline
    runner=run_request_deadline.py
elif [[ ${1:-} == --session-json-only ]]; then
    shift
    name=session_json
    runner=run_session_json.py
elif [[ ${1:-} == --session-rebuild-only ]]; then
    shift
    name=session_rebuild
    runner=run_session_rebuild.py
elif [[ ${1:-} == --session-io-only ]]; then
    shift
    name=session_io
    runner=run_session_io.py
elif [[ ${1:-} == --worker-io-only ]]; then
    shift
    name=worker_io
    runner=run_worker_io.py
elif [[ ${1:-} == --adjust-only ]]; then
    shift
    name=qwen35_adjust
    runner=run_qwen35_adjust.py
elif [[ ${1:-} == --peak-only ]]; then
    shift
    name=qwen35_peak
    runner=run_qwen35_peak.py
elif [[ ${1:-} == --warmup-only ]]; then
    shift
    name=qwen35_warmup
    runner=run_qwen35_warmup.py
elif [[ ${1:-} == --limits-only ]]; then
    shift
    name=qwen35_limits
    runner=run_qwen35_limits.py
elif [[ ${1:-} == --schedule-only ]]; then
    shift
    name=qwen35_schedule
    runner=run_qwen35_schedule.py
elif [[ ${1:-} == --kv-budget-only ]]; then
    shift
    name=qwen35_kv_budget
    runner=run_qwen35_kv_budget.py
elif [[ ${1:-} == --tp-startup-capacity-only ]]; then
    shift
    name=tp_startup_capacity
    runner=run_tp_startup_capacity.py
elif [[ ${1:-} == --capacity-only ]]; then
    shift
    name=qwen35_capacity
    runner=run_qwen35_capacity.py
elif [[ ${1:-} == --tp-utilization-only ]]; then
    shift
    name=qwen35_tp_utilization
    runner=run_qwen35_tp_utilization.py
elif [[ ${1:-} == --tp-budget-only ]]; then
    shift
    name=qwen35_tp_budget
    runner=run_qwen35_tp_budget.py
elif [[ ${1:-} == --memory-only ]]; then
    shift
    name=qwen35_memory
    runner=run_qwen35_memory.py
elif [[ ${1:-} == --index-only ]]; then
    shift
    name=qwen35_index
    runner=run_qwen35_index.py
elif [[ ${1:-} == --recurrent-only ]]; then
    shift
    name=qwen35_recurrent
    runner=run_qwen35_recurrent.py
elif [[ ${1:-} == --conv-only ]]; then
    shift
    name=qwen35_conv
    runner=run_qwen35_conv.py
elif [[ ${1:-} == --kv-only ]]; then
    shift
    name=qwen35_kv
    runner=run_qwen35_kv.py
elif [[ ${1:-} == --layer-fixtures-only ]]; then
    shift
    name=qwen35_layer_fixtures
    runner=qwen35_layer_trace.py
elif [[ ${1:-} == --validation-only ]]; then
    shift
    name=qwen35_validation
    runner=run_qwen35_validation.py
elif [[ ${1:-} == --linear-limit-only ]]; then
    shift
    name=linear_limit
    runner=run_linear_limit.py
elif [[ ${1:-} == --partition-only ]]; then
    shift
    name=qwen35_partition
    runner=run_qwen35_partition.py
elif [[ ${1:-} == --head-norm-only ]]; then
    shift
    name=qwen35_head_norm
    runner=run_qwen35_head_norm.py
elif [[ ${1:-} == --norm-only ]]; then
    shift
    name=qwen35_norm
    runner=run_qwen35_norm.py
elif [[ ${1:-} == --mlp-output-only ]]; then
    shift
    name=qwen35_mlp_output
    runner=run_qwen35_mlp_output.py
elif [[ ${1:-} == --mlp-only ]]; then
    shift
    name=qwen35_mlp
    runner=run_qwen35_mlp.py
elif [[ ${1:-} == --forward-plan-only ]]; then
    shift
    name=forward_plan
    runner=run_forward_plan.py
elif [[ ${1:-} == --worker-sum-only ]]; then
    shift
    name=worker_sum
    runner=run_worker_sum.py
elif [[ ${1:-} == --communicator-shutdown-only ]]; then
    shift
    name=communicator_shutdown
    runner=run_communicator_shutdown.py
elif [[ ${1:-} == --communicator-startup-only ]]; then
    shift
    name=communicator_startup
    runner=run_communicator_startup.py
elif [[ ${1:-} == --startup-weights-only ]]; then
    shift
    name=startup_weights
    runner=run_startup_weights.py
elif [[ ${1:-} == --qwen35-moe-rejection-only ]]; then
    shift
    name=qwen35_moe_rejection
    runner=run_qwen35_moe_rejection.py
elif [[ ${1:-} == --expert-native-only ]]; then
    shift
    name=expert_native
    runner=run_expert_native.py
elif [[ ${1:-} == --expert-concurrency-only ]]; then
    shift
    name=expert_concurrency
    runner=run_expert_concurrency.py
elif [[ ${1:-} == --expert-coordinator-only ]]; then
    shift
    name=expert_coordinator
    runner=run_expert_coordinator.py
elif [[ ${1:-} == --expert-entry-only ]]; then
    shift
    name=expert_entry
    runner=run_expert_entry.py
elif [[ ${1:-} == --expert-generation-only ]]; then
    shift
    name=expert_generation
    runner=run_expert_generation.py
elif [[ ${1:-} == --lookahead-perf-only ]]; then
    shift
    name=lookahead_perf
    runner=run_lookahead_perf.py
elif [[ ${1:-} == --expert-capacity-only ]]; then
    shift
    name=expert_capacity
    runner=run_expert_capacity.py
elif [[ ${1:-} == --expert-group-only ]]; then
    shift
    name=expert_group
    runner=run_expert_group.py
elif [[ ${1:-} == --qwen35-moe-ep-executor-only ]]; then
    shift
    name=qwen35_moe_ep_executor
    runner=run_qwen35_moe_ep_executor.py
elif [[ ${1:-} == --qwen35-moe-registration-only ]]; then
    shift
    name=qwen35_moe_registration
    runner=run_qwen35_moe_registration.py
elif [[ ${1:-} == --qwen35-moe-ep-report-only ]]; then
    shift
    name=qwen35_moe_ep_report
    runner=run_qwen35_moe_ep_report.py
elif [[ ${1:-} == --qwen35-moe-dp-only ]]; then
    shift
    name=qwen35_moe_dp
    runner=run_qwen35_moe_dp.py
elif [[ ${1:-} == --qwen35-moe-tier-only ]]; then
    shift
    name=qwen35_moe_tier
    runner=run_qwen35_moe_tier.py
elif [[ ${1:-} == --qwen35-moe-entry-only ]]; then
    shift
    name=qwen35_moe_entry
    runner=run_qwen35_moe_entry.py
elif [[ ${1:-} == --qwen35-moe-graph-only ]]; then
    shift
    name=qwen35_moe_graph
    runner=run_qwen35_moe_graph.py
elif [[ ${1:-} == --qwen35-moe-generate-only ]]; then
    shift
    name=qwen35_moe_generate
    runner=run_qwen35_moe_generate.py
elif [[ ${1:-} == --qwen35-moe-executor-only ]]; then
    shift
    name=qwen35_moe_executor
    runner=run_qwen35_moe_executor.py
elif [[ ${1:-} == --qwen35-moe-forward-only ]]; then
    shift
    name=qwen35_moe_forward
    runner=run_qwen35_moe_forward.py
elif [[ ${1:-} == --qwen35-moe-linear-only ]]; then
    shift
    name=qwen35_moe_linear
    runner=run_qwen35_moe_linear.py
elif [[ ${1:-} == --qwen35-moe-attention-only ]]; then
    shift
    name=qwen35_moe_attention
    runner=run_qwen35_moe_attention.py
elif [[ ${1:-} == --qwen35-moe-routes-only ]]; then
    shift
    name=qwen35_moe_routes
    runner=run_qwen35_moe_routes.py
elif [[ ${1:-} == --qwen35-moe-device-only ]]; then
    shift
    name=qwen35_moe_device
    runner=run_qwen35_moe_device.py
elif [[ ${1:-} == --qwen35-moe-shards-only ]]; then
    shift
    name=qwen35_moe_shards
    runner=run_qwen35_moe_shards.py
elif [[ ${1:-} == --weights-only ]]; then
    shift
    name=qwen35_weights
    runner=run_qwen35_weights.py
elif [[ ${1:-} == --config-only ]]; then
    shift
    name=qwen35_config
    runner=run_qwen35_config.py
elif [[ ${1:-} == --qwen35-context-only ]]; then
    shift
    name=qwen35_context
    runner=run_qwen35_context.py
elif [[ ${1:-} == --mtp-distribution-only ]]; then
    shift
    name=mtp_distribution
    runner=run_mtp_distribution.py
elif [[ ${1:-} == --coordinator-recovery-only ]]; then
    shift
    name=coordinator_recovery
    runner=run_coordinator_recovery.py
elif [[ ${1:-} == --service-perf-only ]]; then
    shift
    name=service_perf
    runner=run_service_perf.py
elif [[ ${1:-} == --service-soak-only ]]; then
    shift
    name=service_soak
    runner=run_service_soak.py
elif [[ ${1:-} == --mtp-rejection-only ]]; then
    shift
    name=mtp_rejection
    runner=run_mtp_rejection.py
elif [[ ${1:-} == --mixed-recovery-only ]]; then
    shift
    name=mixed_recovery
    runner=run_mixed_recovery.py
elif [[ ${1:-} == --executor-terminal-only ]]; then
    shift
    name=executor_terminal
    runner=run_executor_terminal.py
elif [[ ${1:-} == --model-contract-only ]]; then
    shift
    name=model_contract
    runner=run_model_contract.py
elif [[ ${1:-} == --mtp-guard-only ]]; then
    shift
    name=mtp_guard
    runner=run_mtp_guard.py
elif [[ ${1:-} == --rebuild-gate-only ]]; then
    shift
    name=rebuild_gate
    runner=run_rebuild_gate.py
elif [[ ${1:-} == --sampling-gate-only ]]; then
    shift
    name=sampling_gate
    runner=run_sampling_gate.py
fi
dir="$PWD/test/distributed/results/$(date -u +%Y%m%dT%H%M%SZ)_${name}_$(python3 -c 'import secrets; print(secrets.token_hex(4))')"
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cmd=(python3 "$PWD/test/distributed/$runner" "$@" --output "$dir")
printf '%q ' "${cmd[@]}" >"$dir/command.txt"
printf '\n' >>"$dir/command.txt"
nohup setsid bash -c '
    dir=$1
    shift
    echo "$$" >"$dir/pid"
    "$@"
    code=$?
    printf "%d\n" "$code" >"$dir/exit_code"
    exit "$code"
' launcher "$dir" "${cmd[@]}" </dev/null >"$dir/stdout.log" 2>"$dir/stderr.log" &
pid=$!
until [[ -s "$dir/pid" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
        [[ -s "$dir/pid" ]] && break
        echo "启动失败，检查 $dir/stderr.log" >&2
        exit 1
    fi
    sleep 0.05
done
echo "$dir"
