"""Render selected statistical figures from external source-data tables."""
import argparse
from pathlib import Path
import pandas as pd
from mm_gtgnnwr.figures import calibration,paired_comparison

p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True)
p.add_argument('--scores',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--model',default='MM');a=p.parse_args()
d=pd.read_parquet(a.predictions);q=d[d.model.eq(a.model)]
calibration(q,a.output/'calibration');paired_comparison(pd.read_csv(a.scores),a.output/'paired_rmse',a.model)
