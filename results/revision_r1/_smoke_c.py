import pandas as pd
r=pd.read_csv("/tmp/c_smoke/expC_network_timings_raw.csv")
c=r.groupby(["sequence_id","representation","compression"]).agg(t=("total_ms","median"),B=("payload_bytes","first")).reset_index()
c["an"]=20+c.B*8/1e8*1000
print(c.groupby(["representation","compression"])[["t","an","B"]].median())
