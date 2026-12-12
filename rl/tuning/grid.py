"""Grid search: train one full agent for each value of one setting, and keep the best.

Every agent uses the same random seed, so the setting is the only difference.
"""

from dataclasses import asdict, replace

from rl.agent import Settings
from rl.tuning.base import Outcome, Strategy, register


@register("grid")
class GridSearch(Strategy):
    def run(self, trainer, study):
        setting = self.config["setting"]
        values = self.config["values"]
        moves = self.config["moves"]
        seed = self.config.get("seed", 0)
        base = Settings(**self.config.get("settings", {}))

        records = []
        for number, value in enumerate(values, 1):
            settings = replace(base, **{setting: value})
            key = f"{setting}={value}"
            record = study.get(key)
            if record:
                print(f"\n[{number}/{len(values)}] {key}: already done, {record['score']:.2f} apples")
            else:
                print(f"\n[{number}/{len(values)}] {key}", flush=True)
                agent = trainer.new_agent(key, settings, seed)
                trainer.train(agent, moves)
                score = trainer.score(agent)
                path = study.agent_path(key)
                trainer.save(agent, path)
                record = study.add(key, settings=asdict(settings), moves=agent.moves,
                                   score=score, agent=str(path))
                trainer.release(agent)
                print(f"    {key}: {score:.2f} apples on the validation games", flush=True)
            records.append(record)

        print("\nValidation results:")
        for record in sorted(records, key=lambda r: -r["score"]):
            print(f"  {record['score']:6.2f}  {record['key']}")
        best = max(records, key=lambda r: r["score"])
        return Outcome(Settings(**best["settings"]), study.folder / "agents" / f"{best['key']}.zip")
