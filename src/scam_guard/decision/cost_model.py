"""Realistic expected-cost business model supporting imperfect intervention effectiveness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

ACTIONS: tuple[str, ...] = ("APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK")


@dataclass(frozen=True)
class BusinessCostModel:
    """Configurable business cost & operational friction model.

    ExpectedCost(action | p_fraud) =
        (1 - p_fraud) * Cost(action | legitimate) + p_fraud * Cost(action | fraud)
    """

    fraud_loss_mode: str = "fixed"  # "fixed" | "amount_proportional"
    fixed_fraud_loss: float = 500.0
    amount_loss_fraction: float = 0.25
    min_amount_loss: float = 100.0
    max_amount_loss: float = 2500.0

    step_up_auth_cost: float = 5.0
    step_up_abandonment_rate: float = 0.03
    abandonment_penalty: float = 80.0
    step_up_effectiveness: float = 0.75

    manual_review_cost: float = 25.0
    manual_review_abandonment_rate: float = 0.01
    manual_review_effectiveness: float = 0.90

    false_block_cost: float = 120.0
    fraud_block_effectiveness: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fraud_exposure(self, amounts: np.ndarray | float | None = None) -> np.ndarray | float:
        """Compute fraud loss exposure per observation without inventing currency conversions."""
        if self.fraud_loss_mode == "amount_proportional" and amounts is not None:
            arr = np.asarray(amounts, dtype=float)
            return np.clip(arr * self.amount_loss_fraction, self.min_amount_loss, self.max_amount_loss)
        if amounts is not None and isinstance(amounts, np.ndarray):
            return np.full(len(amounts), self.fixed_fraud_loss, dtype=float)
        return float(self.fixed_fraud_loss)

    @property
    def legit_step_up_cost(self) -> float:
        return self.step_up_auth_cost + (self.step_up_abandonment_rate * self.abandonment_penalty)

    @property
    def legit_review_cost(self) -> float:
        return self.manual_review_cost + (self.manual_review_abandonment_rate * self.abandonment_penalty)

    def expected_action_costs(
        self,
        p_fraud: np.ndarray,
        amounts: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute expected cost vector for each of the 4 actions."""
        p = np.clip(np.asarray(p_fraud, dtype=float), 0.0, 1.0)
        one_minus_p = 1.0 - p
        loss = self.fraud_exposure(amounts)

        cost_approve = p * loss
        cost_step = (
            one_minus_p * self.legit_step_up_cost
            + p * (self.step_up_auth_cost + (1.0 - self.step_up_effectiveness) * loss)
        )
        cost_rev = (
            one_minus_p * self.legit_review_cost
            + p * (self.manual_review_cost + (1.0 - self.manual_review_effectiveness) * loss)
        )
        cost_block = (
            one_minus_p * self.false_block_cost
            + p * ((1.0 - self.fraud_block_effectiveness) * loss)
        )
        return {
            "APPROVE": cost_approve,
            "STEP_UP_AUTH": cost_step,
            "MANUAL_REVIEW": cost_rev,
            "HARD_BLOCK": cost_block,
        }

    def realized_cost(
        self,
        y_true: np.ndarray,
        decisions: np.ndarray,
        amounts: np.ndarray | None = None,
    ) -> float:
        """Compute total realized business cost across all observed outcomes and actions."""
        y = np.asarray(y_true, dtype=int)
        decs = np.asarray(decisions)
        loss = self.fraud_exposure(amounts if amounts is not None else np.zeros(len(y)))
        if np.ndim(loss) == 0:
            loss_arr = np.full(len(y), float(loss), dtype=float)
        else:
            loss_arr = np.asarray(loss, dtype=float)

        is_fraud = y == 1
        is_legit = y == 0

        m_app = decs == "APPROVE"
        m_step = decs == "STEP_UP_AUTH"
        m_rev = decs == "MANUAL_REVIEW"
        m_blk = decs == "HARD_BLOCK"

        total = 0.0
        total += float(loss_arr[is_fraud & m_app].sum())
        total += float((self.step_up_auth_cost + (1.0 - self.step_up_effectiveness) * loss_arr[is_fraud & m_step]).sum())
        total += float((self.manual_review_cost + (1.0 - self.manual_review_effectiveness) * loss_arr[is_fraud & m_rev]).sum())
        total += float(((1.0 - self.fraud_block_effectiveness) * loss_arr[is_fraud & m_blk]).sum())

        total += float((is_legit & m_step).sum()) * self.legit_step_up_cost
        total += float((is_legit & m_rev).sum()) * self.legit_review_cost
        total += float((is_legit & m_blk).sum()) * self.false_block_cost
        return round(total, 2)
