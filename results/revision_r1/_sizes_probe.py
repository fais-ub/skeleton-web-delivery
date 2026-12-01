import pandas as pd
d=pd.read_csv("results/main/sizes.csv")
t=d.groupby("sequence_id").payload_bytes.sum()
print(t.describe()); print("frames", d.groupby("sequence_id").frames.first().describe())
for k,(mb,rtt) in {"c":(1,300),"m":(5,100),"b":(20,40),"f":(100,20)}.items():
  print(k,"one round all clips (min)", (t.sum()*8/(mb*1e6)+ 9*20*rtt/1000)/60)
