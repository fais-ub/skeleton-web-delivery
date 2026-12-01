import pandas as pd
s=pd.read_csv("results/revision_r1/expA_summary.csv")
c=["row","compression","payload_bytes_median","payload_bytes_min","payload_bytes_max","bytes_per_frame_median","reduction_vs_json_raw_pct_median","reduction_vs_json_raw_pct_min","reduction_vs_json_raw_pct_max","reduction_vs_json_same_comp_pct_median","compression_ratio_median","varint_bytes_per_value_median","max_abs_err_mm_max","rmse_mm_median","vel_rmse_mm_s_median","vel_rmse_mm_s_min","vel_rmse_mm_s_max"]
print(s[c].to_csv(index=False,float_format="%.4g"))
