"""Extract a public, signature-replayable report from a completed isolated trial."""
import argparse
import json
from pathlib import Path

if __package__:
    from .verify_open import verify
else:
    from verify_open import verify


def extract(run, pin):
    actors = list(run["actors"].values())
    workers = [a for a in actors if a["role"] == "train"]
    reviewers = [a for a in actors if a["role"] == "review"]
    if (len(reviewers) != 4 or len(workers) != run["training_population"]
            or len(workers) + 6 != run["conductors"] or len(reviewers) + len(workers) != len(actors)
            or not all(a.get("stopped") is True for a in workers)
            or len({a["agent"] for a in actors}) != len(actors)
            or len({len(a["rounds"]) for a in actors}) != 1):
        raise ValueError("incomplete actor or Stop observations")
    report = dict(delegation=run["delegation"], rounds=[], conductors=run["conductors"],
                  stopped=len(workers), platform=run["environment"], seconds=round(run["seconds"], 3))
    fields = ("prefix", "work", "contribution", "first_step_ns", "last_step_ns", "step", "model", "weight_hash")
    for i, row in enumerate(reviewers[0]["rounds"]):
        record = row["record"]
        if any(a["rounds"][i]["record"]["manifest"] != record["manifest"] or
               any(a["rounds"][i][k] != record["manifest"]["model_id" if k == "model" else k]
                   for k in ("model", "weight_hash")) for a in actors):
            raise ValueError("actors did not install the same model")
        observations = [dict(agent=a["agent"], **{k: a["rounds"][i][k] for k in fields}) for a in workers]
        report["rounds"].append(dict(record=record, observations=sorted(observations, key=lambda a: a["agent"])))
    metrics = verify(report, pin=pin)
    return report, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pin = (args.trial/"original-policy.sha256").read_text().strip()
    report, metrics = extract(json.loads((args.trial/"result.json").read_text()), pin)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
