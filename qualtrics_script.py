import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Outcome column (out1..out4) used by each sport, from its position within its group.
SPORT_TO_OUT = {
    "tennis": 1, "rower": 1, "golfer": 1, "xcrunner": 1,
    "cyclist": 2, "swimmer": 2, "gymnast": 2, "fencer": 2,
    "sprinter": 3, "pitcher": 3, "football": 3, "volleyball": 3,
    "soccer": 4, "hockey": 4, "diver": 4, "archer": 4,
}
QUESTIONS = {"1": "Competence", "2": "Grit", "3": "Stakes"}
PAIN = {"S1": "High", "S0": "Low"}
OBSTRUCTION = {"O1": "High", "O0": "Low"}
OUTCOME_ORDER = ["wins", "loses", "ties", "gives up"]
COL_RE = re.compile(r"^R([1-4])_([a-z]+)_(S[01])(O[01])_([123])$")


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    idx = {h: i for i, h in enumerate(header)}
    people = []
    for r in rows[1:]:
        rid = r[idx["ResponseId"]] if "ResponseId" in idx else ""
        if not rid.startswith("R_"):
            continue                      # skips the two Qualtrics label rows
        if r[idx["Status"]] == "Survey Preview":
            continue                      # skips preview runs
        people.append(r)
    return header, idx, people


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    exclude_flat = "--exclude-flat" in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    export, outdir = Path(args[0]), Path(args[1])
    outdir.mkdir(parents=True, exist_ok=True)

    header, idx, people = load(export)
    rating_cols = []
    for h in header:
        m = COL_RE.match(h)
        if m:
            rot, sport, cell, q = m.group(1), m.group(2), m.group(3) + m.group(4), m.group(5)
            if sport not in SPORT_TO_OUT:
                sys.exit("Unknown sport in column name: " + h)
            rating_cols.append((h, rot, sport, cell[:2], cell[2:], q))

    long_rows = []
    kept, dropped_flat, dropped_incomplete = 0, [], []
    for r in people:
        recs = []
        for h, rot, sport, s, o, q in rating_cols:
            v = r[idx[h]].strip()
            if v == "":
                continue
            outcome = r[idx["out%d" % SPORT_TO_OUT[sport]]].strip()
            recs.append({"ResponseId": r[idx["ResponseId"]], "Rotation": int(rot), "Sport": sport,
                         "Pain": PAIN[s], "Obstruction": OBSTRUCTION[o], "Condition": s + o,
                         "Outcome": outcome, "Question": QUESTIONS[q], "Rating": int(v)})
        if len(recs) != 48:
            dropped_incomplete.append((r[idx["ResponseId"]], len(recs)))
            continue
        if exclude_flat and len({x["Rating"] for x in recs}) == 1:
            dropped_flat.append(r[idx["ResponseId"]])
            continue
        long_rows.append(recs)
        kept += 1

    flat = [x for recs in long_rows for x in recs]
    with open(outdir / "ratings_long.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ResponseId", "Rotation", "Sport", "Pain", "Obstruction",
                                          "Condition", "Outcome", "Question", "Rating"])
        w.writeheader()
        w.writerows(flat)

    groups = defaultdict(list)
    for x in flat:
        groups[(x["Pain"], x["Obstruction"], x["Outcome"], x["Question"])].append(x["Rating"])

    cond_order = [(p, o, out) for p in ("High", "Low") for o in ("High", "Low") for out in OUTCOME_ORDER]
    q_order = ["Competence", "Grit", "Stakes"]
    summary = []
    for q in q_order:
        for p, o, out in cond_order:
            vals = groups.get((p, o, out, q), [])
            summary.append({
                "Question": q, "Pain": p, "Obstruction": o, "Outcome": out, "n": len(vals),
                "Mean": round(statistics.mean(vals), 2) if vals else "",
                "SD": round(statistics.stdev(vals), 2) if len(vals) > 1 else "",
                "Min": min(vals) if vals else "", "Max": max(vals) if vals else "",
                "All_ratings": ";".join(str(v) for v in vals),
            })
    with open(outdir / "summary_by_condition.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment
        wb = Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(list(summary[0].keys())[:-1])
        for s in summary:
            ws.append([s[k] for k in list(s.keys())[:-1]])
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "A2"
        for col, wd in zip("ABCDEFGHI", (12, 8, 13, 10, 6, 8, 8, 6, 6)):
            ws.column_dimensions[col].width = wd
        for q in q_order:
            sh = wb.create_sheet(q)
            heads = ["Pain %s / Obstruction %s / %s" % (p, o, out) for p, o, out in cond_order]
            sh.append(heads)
            cols = [groups.get((p, o, out, q), []) for p, o, out in cond_order]
            for i in range(max(len(c) for c in cols)):
                sh.append([c[i] if i < len(c) else None for c in cols])
            for c in sh[1]:
                c.font = Font(bold=True)
                c.alignment = Alignment(wrap_text=True, vertical="top")
            sh.row_dimensions[1].height = 48
            sh.freeze_panes = "A2"
            for i in range(len(cond_order)):
                sh.column_dimensions[sh.cell(row=1, column=i + 1).column_letter].width = 15
        wb.save(outdir / "vignette_results.xlsx")
        wrote_xlsx = True
    except ImportError:
        wrote_xlsx = False

    print("Respondents kept: %d" % kept)
    if dropped_incomplete:
        print("Dropped (not exactly 48 ratings):", dropped_incomplete)
    if exclude_flat:
        print("Dropped as straight-liners:", dropped_flat)
    else:
        flats = [recs[0]["ResponseId"] for recs in long_rows if len({x["Rating"] for x in recs}) == 1]
        if flats:
            print("Note: %d respondent(s) gave the same number to every rating: %s (use --exclude-flat to drop)" % (len(flats), flats))
    ns = sorted({s["n"] for s in summary})
    print("n per condition per question:", ns)
    print("Wrote ratings_long.csv, summary_by_condition.csv" + (", vignette_results.xlsx" if wrote_xlsx else " (openpyxl missing, no xlsx)"))


if __name__ == "__main__":
    main()