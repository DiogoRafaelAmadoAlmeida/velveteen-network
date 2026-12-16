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
    joiners = [a for a in workers if a.get("join_generation") == 1]
    heights = len(reviewers[0]["rounds"]) if reviewers else 0
    if (len(reviewers) != 4 or len(workers) != run["training_population"]
            or len(workers) + 6 != run["conductors"] or len(reviewers) + len(workers) != len(actors)
            or not all(a.get("stopped") is True for a in workers)
            or len({a["agent"] for a in actors}) != len(actors)
            or not heights or len(joiners) != run.get("open_joiners", 0)
            or len(workers) - len(joiners) < 2 or joiners and heights < 2
            or any(type(a.get("join_generation", 0)) is not int
                   or a.get("join_generation", 0) not in (0, 1)
                   or a.get("join_generation", 0) and a["role"] != "train"
                   or len(a["rounds"]) != heights - a.get("join_generation", 0) for a in actors)):
        raise ValueError("incomplete actor or Stop observations")
    report = dict(delegation=run["delegation"], rounds=[], conductors=run["conductors"],
                  stopped=len(workers), platform=run["environment"], seconds=round(run["seconds"], 3))
    fields = ("prefix", "work", "contribution", "first_step_ns", "last_step_ns", "step", "model", "weight_hash")
    if joiners:
        report["inherited"] = sorted([
            dict(agent=a["agent"], **{k: a["inherited"][k] for k in ("generation", "model", "weight_hash", "received")})
            for a in joiners], key=lambda item: item["agent"])
    for i, row in enumerate(reviewers[0]["rounds"]):
        record = row["record"]
        active = [(a, a["rounds"][i - a.get("join_generation", 0)]) for a in actors
                  if a.get("join_generation", 0) <= i]
        if any(r["record"]["manifest"] != record["manifest"] or
               (r["model"], r["weight_hash"]) != (record["manifest"]["model_id"], record["manifest"]["weight_hash"])
               for _, r in active):
            raise ValueError("actors did not install the same model")
        observations = [dict(agent=a["agent"], **{k: r[k] for k in fields}) for a, r in active if a["role"] == "train"]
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
