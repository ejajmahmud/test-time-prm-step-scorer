"""CLI for Test-Time PRM Step Scorer."""
import argparse
import json
from .core import PRMSearchScorer, ReasoningStep


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and prune reasoning paths via PRM")
    parser.add_argument("--input", required=True, help="JSON file containing list of step lists")
    parser.add_argument("--agg", default="geom_mean", choices=PRMSearchScorer.VALID_AGGREGATIONS)
    parser.add_argument("--beam", type=int, default=3, help="Beam width")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as handle:
        raw_paths = json.load(handle)
    paths = [[ReasoningStep(**step) for step in path] for path in raw_paths]
    scorer = PRMSearchScorer(aggregation=args.agg)
    ranked = scorer.rank_paths(paths, beam_width=args.beam)
    for rank, sp in enumerate(ranked, start=1):
        print(f"#{rank} score={sp.score:.4f} vetoed={sp.vetoed} steps={sp.path_ids}")


if __name__ == "__main__":
    main()
