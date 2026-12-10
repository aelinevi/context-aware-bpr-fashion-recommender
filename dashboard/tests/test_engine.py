"""Synthetic code tests only; never passed off as H&M scientific model metrics."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import MODELS, source_history, original_knn_source, knn_prior, recommend_all


def fixture():
    rng=np.random.default_rng(71)
    nu,ni,d=3,30,5
    a={'_n_users':nu,'_n_items':ni,'item_ids':np.array([str(i).zfill(10) for i in range(ni)]),
        'item_season_mask':np.array([(1<<(i%4)) for i in range(ni)],dtype=np.uint8),
        'item_activity_code':np.arange(ni,dtype=np.int16)%3,
        'activity_names':np.array(['Unknown','Casual','Sports']),
        'hist_ptr':np.array([0,4,10,12],dtype=np.int64),
        'hist_items':np.array([0,1,2,3,0,2,4,5,6,7,20,21],dtype=np.int32),
        'train_ptr':np.array([0,8,15,17],dtype=np.int64),
        'train_items':np.array([1,2,3,1,0,2,0,3,0,2,4,5,6,2,7,20,21],dtype=np.int32),
        'knn_neighbors':np.tile(np.arange(4,dtype=np.int32),(ni,1)),
        'knn_similarities':np.full((ni,4),.3,dtype=np.float32),
        'v5_Es':rng.normal(0,.4,(4,d)).astype(np.float32),
        'v5_Ea':rng.normal(0,.2,(3,d)).astype(np.float32),
        'v5_weights':np.array([1.2,.7],dtype=np.float32)}
    for name in ['bpr','v5','recent']:
        a[name+'_P']=rng.normal(0,1,(nu,d)).astype(np.float32)
        a[name+'_Q']=rng.normal(0,1,(ni,d)).astype(np.float32)
        a[name+'_B']=rng.normal(0,.1,ni).astype(np.float32)
    return a


def test_history_latest6():
    a=fixture()
    assert source_history(0,a,6).tolist()==[3,0,2,1]
    assert original_knn_source(0,a).tolist()==[0,1,2,3]


def test_six_models_all_different_contexts_no_train_seen():
    a=fixture()
    out1=recommend_all(0,0,1,a)
    out2=recommend_all(0,3,2,a)
    assert set(out1)==set(MODELS)
    assert all(len(x)==10 and len(set(x))==10 for x in out1.values())
    assert all(not set(x).intersection({0,1,2,3}) for x in out1.values())
    assert out1['BPR V4 (baseline)']==out2['BPR V4 (baseline)']
    assert out1['CA-BPR V5 Joint']!=out2['CA-BPR V5 Joint']


def test_prior_is_max_one():
    a=fixture()
    pri=knn_prior(np.array([2,3,4],dtype=np.int32),a)
    assert pri.shape==(a['_n_items'],)
    assert np.isclose(pri.max(),1)
