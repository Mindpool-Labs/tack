"""Build draft evaluation data offline. Uses only the Python standard library."""

import argparse
import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = json.loads((ROOT / "sources.json").read_text())["banking77"]


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize(text):
    return " ".join(text.split()).lower()


def one_hot(labels, selected):
    return {label: float(label == selected) for label in labels}


def make_case(case_id, family, split, source, state, question, selected):
    if question["type"] == "yes_no":
        labels = ["no", "yes"]
    else:
        labels = [item["id"] for item in question.get("options", question.get("levels", []))]
    return {
        "id": case_id, "family": family, "split": split, "source": source,
        "request": {"version": 1, "state": state, "questions": {"decision": question}},
        "targets": {"decision": one_hot(labels, selected)},
    }


def synthetic_cases(per_family=24):
    if not 1 <= per_family <= 1000:
        raise ValueError("per_family must be in 1..1000")
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    source = {
        "kind": "synthetic", "dataset": "tack-synthetic-v1", "revision": revision,
        "license": "Apache-2.0", "url": "local:tools/build_dataset.py",
    }
    routing = [
        ("support-route", "train", ["invoice question", "application crash", "account closure"],
         ["Billing questions", "Technical failures", "Account administration"]),
        ("message-route", "development", ["meeting invitation", "shipment notice", "security alert"],
         ["Meeting requests", "Delivery updates", "Security warnings"]),
        ("document-route", "calibration", ["purchase invoice", "maintenance manual", "employee contract"],
         ["Invoices", "Technical manuals", "Employment agreements"]),
        ("capability-route", "test", ["format a CSV file using supplied rules", "design a distributed scheduler", "assess competing architecture proposals"],
         ["Mechanical transformation", "System construction", "Comparative judgment"]),
    ]
    cases = []
    for family, split, texts, descriptions in routing:
        for index in range(per_family):
            state = f"Record {index} in {family}: {texts[index % 3]}."
            options = [{"id": f"slot-{n}", "description": description} for n, description in enumerate(descriptions)]
            question = {"type": "choice", "instructions": "Select the option whose description matches this task.", "options": options}
            prefix = f"synthetic:{family}:{index}:"
            base = make_case(prefix + "base", family, split, source, state, question, f"slot-{index % 3}")
            cases.append(base)
            order = copy.deepcopy(base)
            order["id"] = prefix + "order"
            order["request"]["questions"]["decision"]["options"].reverse()
            cases.append(order)
            changed = copy.deepcopy(base)
            changed["id"] = prefix + "criteria"
            for n, option in enumerate(changed["request"]["questions"]["decision"]["options"]):
                option["description"] = descriptions[(n + 1) % 3]
            changed["targets"]["decision"] = one_hot([o["id"] for o in options], f"slot-{(index % 3 - 1) % 3}")
            cases.append(changed)

    for family, split, noun in [
        ("refund-rule", "train", "Refund amount in units"),
        ("storage-rule", "development", "Storage request size in units"),
        ("access-rule", "calibration", "Access review count"),
        ("shipping-rule", "test", "Shipment mass in units"),
    ]:
        for index in range(per_family):
            amount = index + 10
            allowed = index % 2 == 0
            threshold = amount if allowed else amount + 1
            state = {"workflow": family, noun: amount}
            question = {"type": "yes_no", "instructions": f"Is the item eligible? It is eligible exactly when {noun} is at least {threshold}."}
            prefix = f"synthetic:{family}:{index}:"
            cases.append(make_case(prefix + "base", family, split, source, state, question, "yes" if allowed else "no"))
            alternate = {"type": "yes_no", "instructions": f"Is the item eligible? It is eligible exactly when {noun} is at least {amount + 1 if allowed else amount}."}
            cases.append(make_case(prefix + "criteria", family, split, source, state, alternate, "no" if allowed else "yes"))

    for family, split, bands in [
        ("incident-score", "train", ["no service impact", "one team blocked", "all teams blocked"]),
        ("queue-score", "development", ["queue empty", "queue partly full", "queue full"]),
        ("deadline-score", "calibration", ["no deadline", "due this week", "due today"]),
        ("backlog-score", "test", ["zero pending items", "one pending item", "many pending items"]),
    ]:
        for index in range(per_family):
            state = f"Record {index} in {family}: {bands[index % 3]}."
            prefix = f"synthetic:{family}:{index}:"
            for variant, shift in [("base", 0), ("criteria", 1)]:
                levels = [{"id": f"level-{n}", "description": bands[(n + shift) % 3], "value": float(n)} for n in range(3)]
                question = {"type": "score", "instructions": "Use the supplied scale definitions to score this record.", "levels": levels}
                cases.append(make_case(prefix + variant, family, split, source, state, question, f"level-{(index % 3 - shift) % 3}"))
    for case in cases:
        variant = case["id"].rsplit(":", 1)[1]
        if variant in ("order", "criteria"):
            case["diagnostic"] = {
                "kind": "option_order" if variant == "order" else "changed_criteria",
                "base_case_id": case["id"].rsplit(":", 1)[0] + ":base",
                "question_id": "decision",
            }
    return cases


def training_split(group):
    """Keep the previous calibration partition; take development only from train."""
    bucket = int(group[:8], 16) % 5
    return "calibration" if bucket == 0 else ("development" if bucket == 1 else "train")


def deduplicate(rows):
    """Prefer official test rows. Conflicting labels fail instead of guessing."""
    chosen = {}
    dropped = 0
    for row in sorted(rows, key=lambda row: (row["upstream_split"] != "test", row["text"], row["category"])):
        key = normalize(row["text"])
        if key in chosen:
            if chosen[key]["category"] != row["category"]:
                raise ValueError("conflicting BANKING77 labels for normalized state")
            dropped += 1
        else:
            chosen[key] = row
    return list(chosen.values()), dropped


def public_cases(directory, per_label=8):
    if not 1 <= per_label <= 1000:
        raise ValueError("per_label must be in 1..1000")
    for name, checksum in SOURCE["files"].items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f"missing pinned source file: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"source checksum mismatch: {name}")
    categories = json.loads((directory / "categories.json").read_text())
    rows = []
    for split in ("train", "test"):
        with (directory / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["text", "category"]:
                raise ValueError("unexpected BANKING77 CSV schema")
            for row in reader:
                if row["category"] not in categories or not row["text"].strip():
                    raise ValueError("invalid BANKING77 record")
                rows.append({**row, "upstream_split": split})
    rows, dropped = deduplicate(rows)
    buckets = defaultdict(list)
    for row in rows:
        group = digest(normalize(row["text"]))
        split = "test" if row["upstream_split"] == "test" else training_split(group)
        buckets[(split, row["category"])].append((group, row))
    source = {"kind": "public", "dataset": "banking77", "revision": SOURCE["revision"], "license": SOURCE["license"], "url": SOURCE["repository"]}
    options = [{"id": label, "description": label.replace("_", " ")} for label in categories]
    question = {"type": "choice", "instructions": "Select the banking intent that best matches the customer's request.", "options": options}
    cases = []
    for (split, category), records in sorted(buckets.items()):
        for group, row in sorted(records)[:per_label]:
            cases.append(make_case(f"banking77:{group}", f"banking77:{group}", split, source, row["text"], question, category))
    return cases, {"duplicate_rows_removed": dropped, "selected_cases": len(cases), "per_split_label_limit": per_label}


def write_cases(path, cases):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-per-family", type=int, default=24)
    parser.add_argument("--banking77-dir", type=Path)
    parser.add_argument("--public-per-label", type=int, default=8)
    args = parser.parse_args()
    cases = synthetic_cases(args.synthetic_per_family)
    report = {"synthetic_cases": len(cases)}
    if args.banking77_dir:
        public, counts = public_cases(args.banking77_dir, args.public_per_label)
        cases.extend(public)
        report["banking77"] = counts
    write_cases(args.output, cases)
    report["cases"] = len(cases)
    report["splits"] = dict(Counter(case["split"] for case in cases))
    report["sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
