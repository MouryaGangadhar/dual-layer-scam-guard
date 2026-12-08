# Feedback Versioning, Delayed Labels & Selection-Bias Audit

## Append-Only Versioned Feedback Ledger

Analyst investigations evolve over time (initial triage -> chargeback confirmation or customer verification). Overwriting feedback rows destroys audit lineage and conflates tentative states with final ground truth.

Phase 7E upgrades `POST /v1/feedback` and `feedback_records` to an **append-only versioned ledger**:
- Supported statuses:
  - Confirmed ground-truth outcomes: `CONFIRMED_FRAUD`, `CONFIRMED_LEGIT`
  - Unresolved / non-terminal states: `PENDING_INVESTIGATION`, `UNDER_INVESTIGATION`, `UNKNOWN`
- Each submission increments `feedback_version` per `transaction_id`, links `supersedes_feedback_id` to the previous version, and records `outcome_source` (`analyst_review`, `chargeback_feed`, `customer_callback`) and `intervention_outcome`.
- `evaluate_verified_performance` deduplicates `feedback_records` by selecting the **highest `feedback_version` (`ORDER BY feedback_version DESC, id DESC`) per `transaction_id`**.

## Handling Unresolved Labels & Delayed Maturity

1. **Strict Exclusion of Unresolved Labels**: Transactions whose latest feedback is `PENDING_INVESTIGATION`, `UNDER_INVESTIGATION`, or `UNKNOWN` are counted in `unresolved_count` backlog telemetry and are **never coerced to `CONFIRMED_LEGIT`**.
2. **Cohort Maturity Window**: `evaluate_verified_performance` compares confirmed counts against both `total_predictions` (`label_coverage_rate`) and transactions older than `feedback_maturity_hours=24` (`mature_cohort_coverage_rate`) so recent immature predictions do not create misleading drop alerts.
3. **Minimum Sample Gate**: Performance degradation (`PERFORMANCE_DEGRADED`) only fires when `confirmed_count >= 20` and `confirmed_fraud_count >= 5`.

## Selection Bias Risk & Mitigation

In fraud operations, transactions routed to `HARD_BLOCK`, `MANUAL_REVIEW`, or `STEP_UP_AUTH` are investigated far more frequently than `APPROVE` transactions:
- Measuring verified precision/recall solely on intervened cases systematically hides false negatives (`APPROVE` frauds) unless delayed chargebacks or random audits label approved traffic.
- `evaluate_verified_performance` computes `intervened_share_of_labels` and `approved_labeled_count`, raising `selection_bias_warning = True` whenever `> 70%` of confirmed labels originate from intervened decisions or `< 5` approved transactions have confirmed labels.
- Both `/v1/monitoring/feedback-stats`, `/v1/metrics`, and the Streamlit Ops Console (`Tab 6: System & Governance`) surface this disclosure explicitly.
