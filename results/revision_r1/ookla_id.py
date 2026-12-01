"""Ookla Speedtest statistics for Indonesia (revision R1), used for the network profiles.

Inputs (not included): Ookla Speedtest Open Data Q4 2025 tiles from
https://registry.opendata.aws/speedtest-global-performance/ (CC BY-NC-SA 4.0),
2025-10-01_performance_mobile_tiles.parquet saved as mobile.parquet and
2025-10-01_performance_fixed_tiles.parquet saved as fixed.parquet, plus the
Natural Earth admin-0 countries GeoJSON saved as ne.geojson.
Requires numpy, pandas, pyarrow, shapely>=2.
"""
import json, numpy as np, pandas as pd, pyarrow.parquet as pq
from shapely.geometry import shape
from shapely import contains_xy
from shapely.prepared import prep
g=json.load(open('ne.geojson'))
idn=[shape(f['geometry']) for f in g['features'] if f['properties']['ADM0_A3']=='IDN'][0]
def wq(v,w,q):
    o=np.argsort(v); v=v[o]; w=w[o]; c=np.cumsum(w)/w.sum(); return v[np.searchsorted(c,q)]
for t in ['mobile','fixed']:
    df=pq.read_table(f'{t}.parquet',columns=['tile_x','tile_y','avg_d_kbps','avg_lat_ms','tests','devices']).to_pandas()
    b=df[(df.tile_x.between(94.5,141.5))&(df.tile_y.between(-11.5,6.5))]
    m=contains_xy(idn,b.tile_x.values,b.tile_y.values); d=b[m]
    v=d.avg_d_kbps.values/1000; w=d.tests.values.astype(float); L=d.avg_lat_ms.values.astype(float)
    print(t,'tiles',len(d),'tests',int(w.sum()),'devices',int(d.devices.sum()))
    print(' test-weighted mean dl Mbps %.1f'%(np.sum(v*w)/w.sum()), 'median tile dl (test-wt) %.1f'%wq(v,w,.5), 'p10 %.1f p25 %.1f p75 %.1f p90 %.1f'%tuple(wq(v,w,q) for q in [.1,.25,.75,.9]))
    print(' latency test-wt median %.0f p10 %.0f p90 %.0f'%tuple(wq(L,w,q) for q in [.5,.1,.9]))
    for th in [1,5,20,100]: print('  share of tests in tiles with avg dl < %d Mbps: %.1f%%'%(th,100*w[v<th].sum()/w.sum()))
