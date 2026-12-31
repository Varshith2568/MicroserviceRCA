#!/usr/bin/env python3
"""Post-hoc, read-only research evaluation of frozen model bundles and a simple rule baseline.

Run from any directory. Writes only to a NEW output directory; does not train, inject
faults, call Gemini, change data or require Docker. The impairment sensitivity test
uses copies of existing faulty V4 inputs, not newly collected live experiments.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rca-engine"))
from live_feature_builder import build_feature_row

CAUSES = tuple(f"cause_{s}_{f}" for s in ("inventory", "payment")
               for f in ("error", "intermittent_error", "latency"))
CAMPAIGNS = {
    "original": "full_campaign_20261217_01",
    "v4": "v4_full_campaign_20261222_01",
    "extension": "extension_test_20261220_01",
    "unseen_pairing": "unseen_pairing_evaluation_20261222_01",
}
BUNDLES = {
    "V1": "six_cause_model_bundle.joblib",
    "V2": "model_v2/six_cause_model_bundle_v2.joblib",
    "V3": "model_v3/six_cause_model_bundle_v3.joblib",
}
LATENCY_THRESHOLD_S = 0.05


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def labels(record):
    result = {f"cause_{x['service']}_{x['fault_type']}" for x in record["injected_causes"]}
    if not result.issubset(CAUSES):
        raise ValueError(f"Unknown labels: {result - set(CAUSES)}")
    return result


def rule_predict(telemetry, request_outcomes):
    """Fixed exploratory rules, using only observed inputs, not scenario metadata."""
    detected = set()
    for service in ("inventory", "payment"):
        t = telemetry.get(service, {})
        o = request_outcomes.get("order", {}).get("downstream_outcomes", {}).get(service, {})
        if (t.get("avg_latency_s") or 0) > LATENCY_THRESHOLD_S or (o.get("client_timeouts") or 0) > 0:
            detected.add(f"cause_{service}_latency")
        n, errors = o.get("responses_received") or 0, o.get("http_5xx") or 0
        if n and errors == n:
            detected.add(f"cause_{service}_error")
        elif errors:
            detected.add(f"cause_{service}_intermittent_error")
    return detected


def read_campaign(name):
    p = ROOT / "datasets" / name
    manifest = json.loads((p / "manifest.json").read_text())
    records = [json.loads(line) for line in (p / "checkpoint.jsonl").read_text().splitlines() if line.strip()]
    valid = [r for r in records if r["is_valid"] is True]
    ids = [r["trial_id"] for r in records]
    assert len(ids) == len(set(ids))
    assert manifest["complete"] and len(valid) == manifest["valid_trials"]
    assert set(pd.read_csv(p / "valid_trials.csv").trial_id) == {r["trial_id"] for r in valid}
    test_ids = {rid for num, rid in manifest["run_ids"].items() if manifest["run_splits"][num] == "test"}
    test = [r for r in valid if r["run_id"] in test_ids]
    info = {"campaign": name, "test_run_ids": sorted(test_ids),
            "valid": len(valid), "attempts": len(records), "test_trials": len(test),
            "valid_reset_verified": sum(r.get("reset_verified") is True for r in valid),
            "valid_reset_unknown": sum(r.get("reset_verified") is None for r in valid),
            "checkpoint_sha256": sha(p / "checkpoint.jsonl"), "manifest_sha256": sha(p / "manifest.json")}
    return test, info


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    exact = (y == p).all(axis=1)
    return {"trials": len(y), "exact_matches": int(exact.sum()), "exact_match": float(exact.mean()),
            "micro_precision": float(precision_score(y,p,average="micro",zero_division=0)),
            "micro_recall": float(recall_score(y,p,average="micro",zero_division=0)),
            "micro_f1": float(f1_score(y,p,average="micro",zero_division=0)),
            "macro_f1_all_six_labels": float(f1_score(y,p,average="macro",zero_division=0)),
            "tp": int((y & p).sum()), "fp": int((~y & p).sum()), "fn": int((y & ~p).sum()),
            "per_cause": {c: {"support": int(y[:, j].sum()), "tp": int((y[:,j] & p[:,j]).sum()),
                              "fp": int((~y[:,j] & p[:,j]).sum()), "fn": int((y[:,j] & ~p[:,j]).sum())}
                          for j,c in enumerate(CAUSES)}}


def vectors(rows, bundle=None):
    y = np.asarray([[c in labels(r) for c in CAUSES] for r in rows], dtype=bool)
    if bundle is None:
        pred = [rule_predict(r["telemetry"],r["request_outcomes"]) for r in rows]
        return y, np.asarray([[c in q for c in CAUSES] for q in pred], dtype=bool), None
    assert set(bundle["causes"]) == set(CAUSES)
    X = pd.concat([build_feature_row(r["telemetry"],r["request_outcomes"],bundle["feature_columns"])
                   for r in rows], ignore_index=True)
    probs = []
    thresholds = []
    for c in CAUSES:
        v = bundle["models"][c]
        model = v["model"]
        probs.append(model.predict_proba(v["imputer"].transform(X))[:,list(model.classes_).index(1)])
        thresholds.append(v["threshold"])
    prob = np.column_stack(probs)
    return y, prob >= np.asarray(thresholds), prob


def distort(rows, condition):
    """Blind, fixed input masks; do not consult injection labels for which fields to mask."""
    result = copy.deepcopy(rows)
    for r in result:
        if condition in ("payment_histogram_missing", "both"):
            r["telemetry"]["payment"]["avg_latency_s"] = None
            r["telemetry"]["payment"]["request_count"] = None
        if condition in ("downstream_outcomes_missing", "both"):
            r["request_outcomes"]["order"].pop("downstream_outcomes", None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for JSON and per-trial CSV")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(ROOT / "datasets"):
        raise ValueError("Do not write evaluation outputs inside the source datasets")
    out.mkdir(parents=True, exist_ok=False)
    data, campaign_info = {}, {}
    for key, name in CAMPAIGNS.items():
        data[key], campaign_info[key] = read_campaign(name)
    assert [len(data[k]) for k in CAMPAIGNS] == [100,100,6,15]
    assert campaign_info["v4"]["test_run_ids"] == ["9c51ca08-aeec-586a-89e0-1356ceea1fbb"]
    orig = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
    train = {"V1": set(orig.loc[orig.split=="train","trial_id"]),
             **{name:set(pd.read_csv(ROOT / "datasets" / f"model_{name.lower()}" / "features_train.csv").trial_id)
                for name in ("V2","V3")}}
    model_info, bundles = {}, {}
    for key, filename in BUNDLES.items():
        path = ROOT / "rca-engine" / "artifacts" / filename
        bundles[key] = joblib.load(path)
        assert not any(train[key] & {r["trial_id"] for r in rows} for rows in data.values())
        model_info[key] = {"training_trials": len(train[key]), "sha256": sha(path),
                           "features": len(bundles[key]["feature_columns"]), "thresholds": {c: float(bundles[key]["models"][c]["threshold"]) for c in CAUSES}}
    summary = {"protocol": "retrospective exploratory comparison; frozen models; no threshold tuning on test",
               "rule_latency_threshold_s": LATENCY_THRESHOLD_S, "campaigns": campaign_info,
               "models": model_info, "results": {}, "offline_sensitivity": {}}
    detail = []

    def evaluate(key, rows, names, destination):
        destination[key] = {}
        for name in names:
            y,p,probs = vectors(rows,bundles.get(name))
            destination[key][name] = metrics(y,p)
            for i,r in enumerate(rows):
                detail.append({"evaluation":key,"method":name,"trial_id":r["trial_id"],
                               "scenario_id":r["scenario_id"],"truth":";".join(c for j,c in enumerate(CAUSES) if y[i,j]),
                               "prediction":";".join(c for j,c in enumerate(CAUSES) if p[i,j]),
                               "exact":bool((y[i]==p[i]).all()),
                               **{c:float(probs[i,j]) if probs is not None else "" for j,c in enumerate(CAUSES)}})
            print(key, name, destination[key][name]["exact_matches"], "/",len(rows),flush=True)

    for key, rows in data.items():
        evaluate(key, rows, (*BUNDLES,"rules"), summary["results"])
    faulty = [r for r in data["v4"] if labels(r)]
    for condition in ("unaltered_faulty", "payment_histogram_missing", "downstream_outcomes_missing","both"):
        evaluate(condition, faulty if condition=="unaltered_faulty" else distort(faulty,condition),
                 ("V2","rules"), summary["offline_sensitivity"])
    with (out / "predictions.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    (out / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Saved",out)


if __name__ == "__main__":
    main()
