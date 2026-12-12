"""Records a search as it runs, so that a stopped search can carry on.

Everything for one study lives in results/<study>/:

    config.json     the settings file it was started with
    trials.jsonl    one line per finished result
    state.json      anything else a strategy needs to resume
    agents/         saved agents
    logs/           TensorBoard graphs
"""

import json
import os


class Study:
    def __init__(self, folder, config):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / "config.json"
        if saved.exists():
            if json.loads(saved.read_text()) != config:
                raise SystemExit(
                    f"{folder} was started with different settings. "
                    "Use --study to give this search a new name, or delete that folder.")
        else:
            saved.write_text(json.dumps(config, indent=2))
        self.trials_file = folder / "trials.jsonl"
        self.records = {}
        if self.trials_file.exists():
            for line in self.trials_file.read_text().splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.records[record["key"]] = record

    @property
    def resuming(self):
        return bool(self.records)

    def get(self, key):
        """The saved result for `key`, or None if it hasn't finished yet."""
        return self.records.get(key)

    def add(self, key, **data):
        record = {"key": key, **data}
        with self.trials_file.open("a") as file:
            file.write(json.dumps(record) + "\n")
            file.flush()
            os.fsync(file.fileno())
        self.records[key] = record
        return record

    def agent_path(self, name):
        return self.folder / "agents" / f"{name}.zip"

    def load_state(self):
        path = self.folder / "state.json"
        return json.loads(path.read_text()) if path.exists() else None

    def save_state(self, state):
        temporary = self.folder / "state.saving.json"
        temporary.write_text(json.dumps(state, indent=2))
        os.replace(temporary, self.folder / "state.json")
