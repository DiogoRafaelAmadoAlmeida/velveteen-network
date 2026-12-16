"""Replay a disposable sharded enrollment trial without network access."""
import argparse
import json
import math
from pathlib import Path
import re

from velveteen import enrollment as en
from velveteen.dataset import canonical_json
from velveteen.synchronization import SyncPolicy

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "evidence/parallel-v1/discovery.json"


def verify(report):
    """Check all public signatures. The timings and DHT observations are reported measurements."""
    policy = SyncPolicy.parse(report["charter"])
    p = policy.education
    if (policy.export()["schema"] != 4 or p.get("prefix_index_v1") != 1
            or p["generation"] != 0 or p["epoch_length"] != 32 or len(p["issuers"]) != 1):
        raise ValueError("unexpected discovery rehearsal charter")
    member, grant = report["participant"], report["lease"]
    en.verify(p, member, 31, grant)
    try:
        en.verify(p, member, 32, grant)
    except ValueError:
        pass
    else:
        raise ValueError("trial grant outlived its authorized epoch")
    refusal = report["nonrenewal"]
    statement = en.statement(p, member, 0)
    if (canonical_json(refusal["body"]) != canonical_json(statement)
            or en.signer(refusal["signature"], "velveteen-stop-renewal-v1", statement) != p["issuers"][0]):
        raise ValueError("nonrenewal is not signed by the designated issuer")
    events = report["events"]
    steps = [e["event"] for e in events]
    times = [e["seconds"] for e in events]
    if (report["scope"] != "3 local conductors, 1 applicant, 1 registrar, 1 observer, 0 training steps"
            or any(not re.fullmatch("[0-9a-f]{64}", report[field]) for field in ("happ_sha256", "runner_sha256"))
            or steps != ["issuer keyed registration", "applicant keyed registration", "observer keyed registration",
                         "application posted", "issuer verified bound request", "applicant verified lease",
                         "expired lease absent and duplicate grant suppressed", "observer verified provider",
                         "nine synthetic announcements published by one author", "observer reconstructed all rows",
                         "nonrenewal evidence visible"] or any(type(t) not in (int, float)
                         or not math.isfinite(t) or t < 0 for t in times) or times != sorted(times)
            or (events[-2]["parent_rows"], events[-2]["child_rows"]) != (8, 1)):
        raise ValueError("unexpected discovery rehearsal observations")
    return {"signatures": "two validator endorsements, one epoch grant and its nonrenewal",
            "observed_seconds": times[-1], "grant_seconds": round(times[5] - times[3], 3),
            "observed_split": [8, 1], "trained_generations": 0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path, nargs="?", default=REPORT)
    print(json.dumps(verify(json.loads(cli.parse_args().report.read_text())), indent=2))
