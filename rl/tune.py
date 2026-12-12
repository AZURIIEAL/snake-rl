"""Search for good training settings.

    python -m rl.tune --strategy grid    try a few values of one setting
    python -m rl.tune --strategy ga      genetic algorithm over gamma, learning rate and entropy
    python -m rl.tune --strategy pbt     population-based training

Each strategy reads its settings from configs/tuning/<strategy>.toml (or --config).
Results go to results/<study>/. If a search stops, run the same command to carry on.
"""

import argparse
import shutil
import tomllib
from pathlib import Path

from sb3_contrib import MaskablePPO

import rl.tuning.genetic  # noqa: F401  (importing a strategy registers it)
import rl.tuning.grid  # noqa: F401
import rl.tuning.pbt  # noqa: F401
from rl.agent import device
from rl.evaluate import TEST_SEEDS, score_model
from rl.tuning.base import STRATEGIES
from rl.tuning.study import Study
from rl.tuning.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]


def test_score(study, key, path):
    """Average apples on the test games, saved so it's only worked out once."""
    record = study.get(key)
    if record is None:
        print(f"Scoring {path.relative_to(ROOT)} on the test games...", flush=True)
        model = MaskablePPO.load(path, device=device())
        record = study.add(key, score=score_model(model, TEST_SEEDS))
    return record["score"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), help="uses configs/tuning/<strategy>.toml")
    parser.add_argument("--config", type=Path, help="a settings file to use instead")
    parser.add_argument("--study", help="name for this search; defaults to the settings file's name")
    parser.add_argument("--envs", type=int, default=128, help="games played at once while training")
    args = parser.parse_args()
    if not (args.strategy or args.config):
        parser.error("give --strategy or --config")

    config_path = args.config or ROOT / "configs" / "tuning" / f"{args.strategy}.toml"
    config = tomllib.loads(config_path.read_text())
    name = config.get("strategy")
    if name not in STRATEGIES:
        parser.error(f"{config_path} must set strategy to one of: {', '.join(sorted(STRATEGIES))}")
    if args.strategy and args.strategy != name:
        parser.error(f"{config_path} is for strategy '{name}', not '{args.strategy}'")

    study_name = args.study or config_path.stem
    study = Study(ROOT / "results" / study_name, config)
    print(f"Study '{study_name}' using strategy '{name}'"
          + (", carrying on from where it stopped" if study.resuming else ""), flush=True)

    outcome = STRATEGIES[name](config).run(Trainer(study, envs=args.envs), study)

    # Final check on games no strategy has seen
    run = f"tuned-{study_name}"
    (ROOT / "models" / run).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(outcome.agent, ROOT / "models" / run / "latest.zip")
    rows = [(f"Best found ({outcome.settings.describe()})", test_score(study, "test:best", outcome.agent))]
    baseline = config.get("compare_with")
    if baseline and (ROOT / "models" / baseline / "latest.zip").exists():
        rows.append((f"Run '{baseline}'", test_score(study, f"test:{baseline}",
                                                     ROOT / "models" / baseline / "latest.zip")))

    print(f"\nAverage apples over {len(TEST_SEEDS)} test games:")
    for label, score in rows:
        print(f"  {score:6.2f}  {label}")
    print(f"\nWatch the best agent:  python -m game.play --player ai --run {run}")


if __name__ == "__main__":
    main()
