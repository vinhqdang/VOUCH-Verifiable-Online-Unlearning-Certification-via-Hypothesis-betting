"""Write pgfplots coordinates: organic probe advantage vs canary-cohort advantage, all real-data configurations."""
import json, os
CFG = ["realdata_pythia410m_analysis.json", "realdata_pythia410m_ga_analysis.json",
       "realdata_pythia1b_analysis.json", "realdata_amazon_410m_analysis.json",
       "realdata_qwen05b_analysis.json"]
here = os.path.dirname(os.path.abspath(__file__))
coords = {"real_r1": [], "secret": [], "trap": []}
for f in CFG:
    P = json.load(open(os.path.join(here, "..", "results", f)))["pooled"]
    for s in sorted({k.split("/")[0] for k in P}):
        x = P[s + "/probe_r1"]["adv"]
        for c in coords:
            coords[c].append("(%.4f,%.4f)" % (x, P[s + "/" + c]["adv"]))
out = os.path.join(here, "..", "journal", "tables", "fig_agreement_coords.tex")
with open(out, "w") as fh:
    for c, name in [("real_r1", "Real"), ("secret", "Secret"), ("trap", "Trap")]:
        fh.write("\\def\\coords%s{%s}\n" % (name, " ".join(coords[c])))
print(out)
