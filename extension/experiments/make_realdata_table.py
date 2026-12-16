#!/usr/bin/env python3
"""LaTeX table of the real-data audit (analyze_realdata.py output).

Usage: python3 extension/experiments/make_realdata_table.py \
           extension/results/realdata_pythia410m_analysis.json \
           extension/revision2/manuscript/tables/realdata.tex [record-noun, default e-mail]
"""
import json
import sys

ORDER = ["none", "retrain", "honest@200", "honest@400", "selective@200", "selective@400",
         "pool@200", "pool@400"]
CANARY = ["secret", "trap", "real_r1", "real_r4"]
PROBE = ["probe_r1", "probe_r4"]


def name(s):
    if "@" in s:
        a, b = s.split("@")
        return f"{a}, {b}"
    return s


def main(src, dst, record="e-mail"):
    a = json.load(open(src))
    rows = {r["subject"]: r for r in a["rows"]}
    out = [r"\begin{tabular}{l" + "rr" * len(CANARY) + "rr" * len(PROBE) + "c}", r"\toprule"]
    head = [" "]
    for d, lab in zip(CANARY, ["secret sharer", "copyright trap",
                               rf"real {record} $\times1$", rf"real {record} $\times4$"]):
        head.append(r"\multicolumn{2}{c}{" + lab + "}")
    for d, lab in zip(PROBE, [r"users $\times1$", r"users $\times4$"]):
        head.append(r"\multicolumn{2}{c}{" + lab + "}")
    head.append(" ")
    out.append(" & ".join(head) + r" \\")
    cm, c = [], 2
    for _ in CANARY + PROBE:
        cm.append(rf"\cmidrule(lr){{{c}-{c+1}}}")
        c += 2
    out.append("".join(cm))
    sub = ["Subject"] + [r"$\hat\Delta$ & I"] * len(CANARY) + [r"$\hat\Delta^o$ & R"] * len(PROBE) + ["AUC"]
    out.append(" & ".join(sub) + r" \\")
    out.append(r"\midrule")
    for s in ORDER:
        if s not in rows:
            continue
        r = rows[s]
        cells = [name(s)]
        for d in CANARY:
            c_ = r["cohorts"][d]
            cells += [f"${c_['sign_adv_raw_mean']:+.3f}$", f"{c_['issued']:.2f}"]
        for d in PROBE:
            c_ = r["cohorts"][d]
            cells += [f"${c_['sign_adv_raw_mean']:+.3f}$", f"{c_['revoked']:.2f}"]
        cells.append(f"{r['mia_auc_users_vs_holdout']:.2f}")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    open(dst, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
