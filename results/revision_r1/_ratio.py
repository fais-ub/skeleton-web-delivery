import pandas as pd
c=pd.read_csv("results/revision_r1/expC_per_clip_config.csv")
s=c.groupby(["profile","representation","compression"]).measured_over_analytic.agg(["median","min","max"]).round(3)
print(s.to_csv())
print("overall abs diff ms by profile:"); print(c.groupby("profile").measured_minus_analytic_ms.describe()[["50%","min","max"]].round(1))
