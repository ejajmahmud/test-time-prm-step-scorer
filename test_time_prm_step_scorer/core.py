"""Process Reward Model step-level aggregator and beam-pruning scorer."""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class ReasoningStep:
    step_id: str
    text: str
    prm_prob: float
    verifier_passed: Optional[bool] = None
    tokens: int = 64


@dataclass
class ScoredPath:
    path_ids: List[str]
    score: float
    step_scores: List[float]
    min_step_score: float
    vetoed: bool
    veto_reason: Optional[str] = None
    total_tokens: int = 0
    metadata: Dict[str, float] = field(default_factory=dict)


class PRMSearchScorer:
    """Aggregates per-step PRM probabilities and prunes tree-of-thought beams."""

    VALID_AGGREGATIONS = ("prod", "min", "mean", "geom_mean", "log_odds")

    def __init__(
        self,
        aggregation: str = "geom_mean",
        veto_threshold: float = 0.2,
        length_penalty: float = 0.0,
        diversity_weight: float = 0.1,
    ):
        if aggregation not in self.VALID_AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation '{aggregation}'. Choose from {self.VALID_AGGREGATIONS}")
        if not 0.0 <= veto_threshold < 1.0:
            raise ValueError("veto_threshold must be in [0.0, 1.0)")
        self.aggregation = aggregation
        self.veto_threshold = veto_threshold
        self.length_penalty = length_penalty
        self.diversity_weight = diversity_weight

    def score_path(self, steps: Sequence[ReasoningStep]) -> ScoredPath:
        if not steps:
            raise ValueError("A reasoning path must contain at least one step")

        probs: List[float] = []
        vetoed = False
        veto_reason: Optional[str] = None
        total_tokens = 0

        for idx, step in enumerate(steps):
            if not 0.0 <= step.prm_prob <= 1.0:
                raise ValueError(f"Step {step.step_id} prm_prob={step.prm_prob} must be in [0.0, 1.0]")
            total_tokens += max(0, step.tokens)
            p = min(max(step.prm_prob, 1e-6), 1.0 - 1e-6)
            probs.append(p)
            if step.verifier_passed is False and not vetoed:
                vetoed = True
                veto_reason = f"Deterministic verifier failed at step {idx} ({step.step_id})"
            elif step.prm_prob < self.veto_threshold and not vetoed:
                vetoed = True
                veto_reason = f"Step {idx} ({step.step_id}) score {step.prm_prob:.3f} < veto {self.veto_threshold:.3f}"

        if self.aggregation == "prod":
            raw = 1.0
            for p in probs:
                raw *= p
        elif self.aggregation == "min":
            raw = min(probs)
        elif self.aggregation == "mean":
            raw = sum(probs) / len(probs)
        elif self.aggregation == "geom_mean":
            raw = math.exp(sum(math.log(p) for p in probs) / len(probs))
        else:  # log_odds normalized via sigmoid
            avg_logit = sum(math.log(p / (1.0 - p)) for p in probs) / len(probs)
            raw = 1.0 / (1.0 + math.exp(-avg_logit))

        penalized = max(0.0, raw - (self.length_penalty * len(probs)))
        if vetoed:
            penalized *= 0.05

        return ScoredPath(
            path_ids=[s.step_id for s in steps],
            score=round(penalized, 6),
            step_scores=[round(s.prm_prob, 4) for s in steps],
            min_step_score=round(min(s.prm_prob for s in steps), 4),
            vetoed=vetoed,
            veto_reason=veto_reason,
            total_tokens=total_tokens,
            metadata={"raw_agg": round(raw, 6)},
        )

    def rank_paths(
        self,
        paths: Sequence[Sequence[ReasoningStep]],
        beam_width: Optional[int] = None,
        drop_vetoed: bool = False,
    ) -> List[ScoredPath]:
        if beam_width is not None and beam_width <= 0:
            raise ValueError("beam_width must be positive")
        scored = [self.score_path(p) for p in paths]
        if drop_vetoed:
            scored = [sp for sp in scored if not sp.vetoed]

        # Greedy diversity-aware beam selection penalizing shared root step IDs.
        remaining = sorted(scored, key=lambda x: (x.score, x.min_step_score), reverse=True)
        selected: List[ScoredPath] = []
        root_counts: Dict[str, int] = {}

        limit = beam_width if beam_width is not None else len(remaining)
        while remaining and len(selected) < limit:
            best_idx = 0
            best_adj = -1e9
            for idx, cand in enumerate(remaining):
                root = cand.path_ids[0]
                penalty = self.diversity_weight * root_counts.get(root, 0)
                adj = cand.score - penalty
                if adj > best_adj:
                    best_adj = adj
                    best_idx = idx
            chosen = remaining.pop(best_idx)
            root_counts[chosen.path_ids[0]] = root_counts.get(chosen.path_ids[0], 0) + 1
            selected.append(chosen)
        return selected
