import glob, json, sys
from research.localizer.validate import report
L = sys.argv[1]
want = {p.split("/")[-2] for p in glob.glob(f"{L}/spikes/**/run.json", recursive=True)}
got, rows = set(), []
for p in sorted(glob.glob(f"{L}/per_run/*/localize_report.json")):
    got.add(p.split("/")[-2]); rows += json.load(open(p))["rows"]
rep = {"missing_runs": sorted(want - got), "rows": rows, **report(rows)}
json.dump(rep, open(f"{L}/localize_report_all.json", "w"), indent=2)
print("REPORT runs", len(got), "of", len(want), "rows", len(rows), "missing", sorted(want - got))
print(json.dumps(rep["separation"])[:1500]); print(json.dumps(rep["selection_agreement"])[:800])
