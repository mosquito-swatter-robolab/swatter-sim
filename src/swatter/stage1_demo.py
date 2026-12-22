import argparse
from collections.abc import Sequence
from pathlib import Path

from swatter.eval.seeds import DEV_SEEDS
from swatter.sim.camera_demo import CADENCE_TICKS, MAX_DEMO_TICKS, DemoOutcome, run_camera_demo

DEFAULT_MODEL_PATH = Path(__file__).parent / "assets" / "mycobot_280_m5.xml"


def run_demo(
    model_path: Path,
    seeds: tuple[int, ...],
    *,
    width_px: int = 1920,
    height_px: int = 1080,
    max_ticks: int = MAX_DEMO_TICKS,
) -> DemoOutcome:
    return run_camera_demo(
        model_path,
        seeds,
        width_px=width_px,
        height_px=height_px,
        max_ticks=max_ticks,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run paired camera-based arm interception episodes.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.episodes < 1:
        raise SystemExit("--episodes must be positive")
    if args.episodes > len(DEV_SEEDS):
        raise SystemExit(f"--episodes must not exceed {len(DEV_SEEDS)} development seeds")
    outcome = run_demo(args.model, DEV_SEEDS[: args.episodes], width_px=args.width, height_px=args.height)
    print(f"horizon_ticks={MAX_DEMO_TICKS} camera_cadence_ticks={CADENCE_TICKS}")
    print(
        f"tracking episodes={outcome.tracking.episodes} camera_locks={sum(r.lock_tick is not None for r in outcome.tracking.results)} hits={outcome.tracking.hits} hit_ticks={[r.hit_tick for r in outcome.tracking.results]} rate_ci={outcome.tracking.hit_rate_ci}"
    )
    print(
        f"baseline episodes={outcome.baseline.episodes} camera_locks={sum(r.lock_tick is not None for r in outcome.baseline.results)} hits={outcome.baseline.hits} hit_ticks={[r.hit_tick for r in outcome.baseline.results]} rate_ci={outcome.baseline.hit_rate_ci}"
    )
    print(f"renderer_calls tracking={outcome.tracking_render_calls} baseline={outcome.baseline_render_calls}")
    print(
        f"paired_difference={outcome.comparison.difference:.3f} ci={outcome.comparison.difference_ci} p={outcome.comparison.p_value:.4g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
