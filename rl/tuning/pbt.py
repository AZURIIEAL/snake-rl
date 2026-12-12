"""Population-based training: a group of agents train side by side and improve each other.

Every round, each agent trains for a while and is scored on the validation games. Then the
weakest agents copy the brain of the strongest (exploit), and take the strongest agent's
settings with a random change of x0.8 or x1.2 (explore). Bad settings are dropped part-way
through, instead of being trained to the end, and the settings can change as training goes on.

Based on Jaderberg et al., "Population Based Training of Neural Networks" (DeepMind, 2017).

All agents are saved after every round, so a stopped search carries on from the last round.
"""

import random
from dataclasses import asdict

from rl.agent import Settings
from rl.tuning.base import Outcome, Strategy, register
from rl.tuning.space import SearchSpace


@register("pbt")
class PopulationBasedTraining(Strategy):
    def run(self, trainer, study):
        c = self.config
        size, interval = c["population"], c["interval"]
        rounds = -(-c["moves"] // interval)
        replace_count = min(size // 2, max(1, int(size * c.get("fraction", 0.25))))
        factors = c.get("factors", [0.8, 1.2])
        seed = c.get("seed", 0)
        space = SearchSpace(c["ranges"])
        names = [f"agent{i}" for i in range(1, size + 1)]

        state = study.load_state()
        if state:
            agents = [trainer.load(name, study.agent_path(name), seed + i) for i, name in enumerate(names)]
            history = state["history"]
        else:
            rng = random.Random(f"{seed}-start")
            starts = [Settings(**c.get("settings", {}))] + [space.random(rng) for _ in range(size - 1)]
            agents = [trainer.new_agent(name, settings, seed + i)
                      for i, (name, settings) in enumerate(zip(names, starts))]
            history = []

        for number in range(len(history) + 1, rounds + 1):
            print(f"\nRound {number}/{rounds}", flush=True)
            for agent in agents:
                trainer.train(agent, interval)
            scores = {agent.name: trainer.score(agent) for agent in agents}
            ranked = sorted(agents, key=lambda a: -scores[a.name])
            for agent in ranked:
                study.add(f"round{number}-{agent.name}", settings=asdict(agent.settings),
                          moves=agent.moves, score=scores[agent.name])
                print(f"  {scores[agent.name]:6.2f}  {agent.name}  ({agent.settings.describe()})")

            copies = []
            if number < rounds:
                rng = random.Random(f"{seed}-{number}")
                for loser, winner in zip(ranked[-replace_count:], ranked[:replace_count]):
                    settings = space.perturb(rng, winner.settings, factors)
                    trainer.copy_brain(winner, loser)
                    trainer.change_settings(loser, settings)
                    copies.append({"agent": loser.name, "copied": winner.name, "settings": asdict(settings)})
                    print(f"  {loser.name} copies {winner.name}, now {settings.describe()}")

            history.append({"round": number, "scores": scores, "copies": copies})
            for agent in agents:
                trainer.save(agent, study.agent_path(agent.name))
            study.save_state({"history": history})

        final = history[-1]["scores"]
        best = max(agents, key=lambda a: final[a.name])
        return Outcome(best.settings, study.agent_path(best.name))
