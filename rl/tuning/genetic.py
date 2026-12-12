"""Genetic algorithm: breed good settings from a population of short training runs.

Each generation:
  1. Every new member is trained for a short run and scored on the validation games.
  2. The best few ("elites") carry over to the next generation unchanged, with their scores.
  3. The rest of the next generation are children. Each child takes each setting from one
     of two parents (crossover), then every setting is nudged at random (mutation).
     Parents are chosen by tournament: pick a few members at random, and the best one wins.

The winner is then retrained for a full run, because short runs favour settings that
learn fast early on, such as a lower gamma.

Breeding uses a random generator seeded by the generation number, so a stopped search
rebuilds exactly the same generations from its saved scores and carries on.
"""

import random
from dataclasses import asdict

from rl.agent import Settings
from rl.tuning.base import Outcome, Strategy, register
from rl.tuning.space import SearchSpace


@register("ga")
class GeneticAlgorithm(Strategy):
    def run(self, trainer, study):
        c = self.config
        size, generations, moves = c["population"], c["generations"], c["moves"]
        elites, tournament, strength = c.get("elites", 2), c.get("tournament", 3), c.get("mutation", 0.25)
        seed = c.get("seed", 0)
        space = SearchSpace(c["ranges"])
        start = Settings(**c.get("settings", {}))

        members = []
        for generation in range(1, generations + 1):
            rng = random.Random(f"{seed}-{generation}")
            if generation == 1:
                kept = []
                newcomers = [start] + [space.random(rng) for _ in range(size - 1)]
            else:
                ranked = sorted(members, key=lambda r: -r["score"])
                kept = ranked[:elites]
                newcomers = []
                for _ in range(size - elites):
                    mum, dad = self._pick(rng, ranked, tournament), self._pick(rng, ranked, tournament)
                    child = space.crossover(rng, Settings(**mum["settings"]), Settings(**dad["settings"]))
                    newcomers.append(space.mutate(rng, child, strength))

            print(f"\nGeneration {generation}/{generations}", flush=True)
            for record in kept:
                print(f"  kept {record['key']}: {record['score']:.2f} apples")
            fresh = [self._evaluate(trainer, study, f"gen{generation}-{i}", settings,
                                    seed * 1000 + generation * 100 + i, moves)
                     for i, settings in enumerate(newcomers, 1)]
            members = kept + fresh
            best = max(members, key=lambda r: r["score"])
            print(f"  best so far: {best['key']}, {best['score']:.2f} apples "
                  f"({Settings(**best['settings']).describe()})", flush=True)

        winner = Settings(**max(members, key=lambda r: r["score"])["settings"])
        print(f"\nRetraining the winner for {c['final_moves']:,} moves", flush=True)
        path = study.agent_path("final")
        if not study.get("final"):
            agent = trainer.new_agent("final", winner, seed)
            trainer.train(agent, c["final_moves"])
            study.add("final", settings=asdict(winner), moves=agent.moves, score=trainer.score(agent))
            trainer.save(agent, path)
            trainer.release(agent)
        return Outcome(winner, path)

    @staticmethod
    def _pick(rng, members, tournament):
        return max(rng.sample(members, min(tournament, len(members))), key=lambda r: r["score"])

    @staticmethod
    def _evaluate(trainer, study, key, settings, seed, moves):
        record = study.get(key)
        if record:
            if record["settings"] != asdict(settings):
                raise SystemExit(f"Saved result for {key} doesn't match the rebuilt generation. "
                                 "The settings file or code may have changed; start a new --study.")
            print(f"  {key}: already done, {record['score']:.2f} apples")
            return record
        print(f"  {key}", flush=True)
        agent = trainer.new_agent(key, settings, seed)
        trainer.train(agent, moves)
        score = trainer.score(agent)
        record = study.add(key, settings=asdict(settings), moves=agent.moves, score=score)
        trainer.release(agent)
        print(f"    {key}: {score:.2f} apples on the validation games", flush=True)
        return record
