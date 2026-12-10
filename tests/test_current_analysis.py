from pathlib import Path
import ast,json
import numpy as np
from mm_gtgnnwr.measurement import midrank,design
from mm_gtgnnwr.video import normalize_video8
from mm_gtgnnwr.evaluation import metrics
from mm_gtgnnwr.equity import health_equity,supported_gap

def test_fitting_midrank_ties():
    out=midrank(np.array([0.,1.,2.]),np.array([0.,0.,2.]))
    np.testing.assert_allclose(out,[1/3,2/3,5/6])

def test_missing_pairs_retain_rows_and_flags():
    o=np.full((4,8),.2);s=np.full((4,8),.8);o[3,0]=np.nan
    x,raw=design(np.ones((4,2)),o,s,np.zeros(4),np.zeros(4),3)
    assert x.shape[0]==4 and np.isfinite(x).all()
    assert not raw['pair_valid'][3,0] and np.isnan(raw['raw_d'][3,0])

def test_equity_zero_is_retained():
    z=health_equity(10,20,-1,-1,10,10)
    assert z['health_change']==-1 and z['absolute_gap_change']==0
    assert not health_equity(10,20,-1,-1,9,10)['qualified']

def test_joint_rank_support():
    np.testing.assert_allclose(supported_gap([1,-1],[.1,.9]),[.2,-.2])

def test_metrics_keep_extreme_predictions():
    z=metrics([1,2,3],[1,2,30])
    assert z['n']==3 and z['r2']<0

def test_workflow_sources_parse_and_match_manifest():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'data_manifest/current_workflow_sources.json').read_text(encoding='utf8'))
    import hashlib
    assert len(data['files'])>=100
    for r in data['files']:
        p=root/r['path'];ast.parse(p.read_text(encoding='utf8'))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['public_sha256']

def test_normalization_keeps_missing_video_explicit():
    raw=np.zeros((4,8));raw[1]=1;raw[2]=2
    v,_=normalize_video8(raw,[True,True,True,False],np.ones(4),3,True)
    assert v.shape==(4,18) and np.isfinite(v).all()
    assert (v[3,:16]==0).all() and v[3,17]==0
