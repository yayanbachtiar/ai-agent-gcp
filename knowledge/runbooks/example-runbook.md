# Example Runbook — High HTTP 5xx Rate

## Symptoms
- Alert fires for HTTP 5xx > 0 on a Cloud Run service.

## Triage Steps
1. Run `get_gcp_metrics` to check Latency p95, CPU/Memory, and Cloud SQL health.
2. Run `get_ci_status` to check whether a deploy happened in the last 2 hours.
3. Run `list_cloud_run_revisions` to identify the last known healthy revision.
4. If correlated with a recent deploy, call `propose_rollback` and wait for human approval.
