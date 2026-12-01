import pandas as pd
a=pd.read_csv("results/revision_r1/expA_per_clip.csv"); m=pd.read_csv("results/main/sizes.csv")
mp={"json":"json","protobuf_f32":"protobuf","qd_0.1mm":"qd_protobuf"}
x=a[a.row.isin(mp)].assign(representation=lambda d:d.row.map(mp))
j=x.merge(m,on=["sequence_id","representation","compression"],suffixes=("_r1","_main"))
print("rows",len(j),"identical payload bytes:",(j.payload_bytes_r1==j.payload_bytes_main).all())
print("D-only max verified err",a[a.representation=="d_only"].verified_max_abs_err_m.max())
