"""Cross-check the published headline values from the de-identified tables."""
from statistics import mean
import re

from summarize import HERE, AGG, SEEDS, audit, check, index, near, read


def main():
    curves = audit()
    page = (HERE/"README.md").read_text()
    for link in re.findall(r'\]\(([^)]+)\)',page):
        check((HERE/link).is_file(), f"broken link {link}")
    for seed,n_seen,m_seen,n_u,m_u in ((157,356,141,60,32),(887,320,142,96,42),(2357,339,148,77,39),
                                        (6101,340,145,76,41),(12203,346,138,70,35)):
        for g,n,m in (("seen",n_seen,m_seen),("u_only",n_u,m_u)):
            for metric,val in (("rows",n),("molecules",m)):
                near(curves[seed,"S",333,g][metric],val)
    summary = index(read(HERE/"summary.csv"),"left","right","weighting","endpoint","group","omit")
    contribution = index(read(HERE/"contribution_summary.csv"),"left","right","weighting","component","omit")
    for (a,b,w,k,o),value in contribution.items():
        if k=="total":
            near(value["mean"],summary[a,b,w,"aulc","all",o]["mean"])
            near(value["mean"],sum(float(contribution[a,b,w,g,o]["mean"]) for g in ("seen","u_only")))
        if o=="":
            check(f'{float(value["mean"]):+.8f}'.replace("-","−") in page,"decomposition drift")
    for r in read(HERE/"contribution_nodes.csv"):
        check(abs(float(r["residual"]))<1.95e-16, "decomposition residual greater than reported")
    for row in read(HERE/"deletion_bounds.csv"):
        if row["left"]=="S3N" and row["right"]=="S6N":
            check((float(row["maximum"]) < 0) == (row["endpoint"]=="aulc"), "deletion sensitivity changed")
            if row["endpoint"]=="aulc":
                for k in ("minimum","maximum"):
                    check(f'{float(row[k]):.6f}'.replace("-","−") in page, "deletion bound drift")
    snapshots = read(HERE/"coverage_snapshot.csv")
    for group,expected,sign in (("left",-9.710,-1),("right",2.718,1)):
        values = [float(x["sse_delta"]) for x in snapshots if x["left"]=="S3N" and x["right"]=="N"
                  and x["budget"]==429 and x["group"]==group]
        check(len(values)==5 and all(v*sign>0 for v in values),"wrong dynamic direction")
        near(mean(values),expected,.0005)
    original = read(HERE.parents[1]/"scientific_ivr_complementarity_20261212/mechanism/aggregates/development.csv")
    legacy, = [r for r in original if r["seed"]==6101 and r["before"]=="N" and r["after"]=="S"
               and r["axis"]=="initial_tail_by_coverage" and r["group"]=="tail_S"]
    for r in read(AGG/"difficulty.csv"):
        if r["group"]=="fixed_11":
            near(legacy[r["arm"]+"_normalized_sse"],r["sse"])
            check(int(legacy["n"])==r["rows"]==11 and r["molecules"]==9,"historical stratum drift")
    print("PASS report links, baseline support, signed differences, leave-one sums, deletion bounds,")
    print("     same-support snapshots and original 6101 stratum. All five planned seeds retained.")


if __name__=="__main__":
    main()
