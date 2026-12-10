"""Inference enam model CA-BPR. Port kode scoring dari notebook
CABPR_V5_ADAPTIVE_ACTIVITY_FUSION_CELL_PER_CELL.ipynb (cells 11, 14, 26, 30).
Tidak mengakses ground truth validation/test, dan tidak melatih ulang model.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import json
import numpy as np

MODELS = [
    'BPR V4 (baseline)',
    'CA-BPR V5 Joint',
    'CA-BPR V5 Recent90',
    'V5 Joint + KNN8',
    'Recent90 + KNN8',
    'Recent90 + KNN8 Tail-6',
]
SEASONS = ['Spring', 'Summer', 'Autumn', 'Winter']  # mengikuti indeks training V4

class AssetError(RuntimeError):
    pass


def load_assets(folder: str | Path) -> dict:
    folder = Path(folder).expanduser()
    manifest_file = folder / 'manifest.json'
    if not manifest_file.is_file():
        raise AssetError('Aset model belum disiapkan. Jalankan: python prepare_assets.py --root "E:\\TA"')
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    if manifest.get('status') != 'ready' or manifest.get('scorer_version') != 'six-model-v1':
        raise AssetError('Manifest aset tidak kompatibel; jalankan ulang prepare_assets.py')
    keys = [
        'bpr_P', 'bpr_Q', 'bpr_B', 'v5_P', 'v5_Q', 'v5_B', 'v5_Es', 'v5_Ea', 'v5_weights',
        'recent_P', 'recent_Q', 'recent_B', 'hist_ptr', 'hist_items', 'knn_neighbors',
        'knn_similarities', 'item_ids', 'item_season_mask', 'item_activity_code',
        'activity_names', 'val_activity', 'train_ptr', 'train_items', 'demo_users',
    ]
    arrays = {}
    for key in keys:
        p = folder / (key + '.npy')
        if not p.is_file():
            raise AssetError(f'Aset belum lengkap: {p.name}')
        arrays[key] = np.load(p, mmap_mode='r', allow_pickle=False)
    n_users, dim = arrays['bpr_P'].shape
    n_items = len(arrays['item_ids'])
    for prefix in ('bpr','v5','recent'):
        if arrays[prefix+'_P'].shape != (n_users,dim):
            raise AssetError(f'{prefix} embedding user tidak kompatibel')
        if arrays[prefix+'_Q'].shape != (n_items,dim):
            raise AssetError(f'{prefix} embedding item tidak kompatibel')
        if arrays[prefix+'_B'].shape != (n_items,):
            raise AssetError(f'{prefix} item bias tidak kompatibel')
    if arrays['v5_Es'].shape != (4,dim):
        raise AssetError('Es shape bukan (4, dim)')
    if arrays['v5_Ea'].shape != (len(arrays['activity_names']),dim):
        raise AssetError('Ea tidak cocok dengan jumlah activity')
    if arrays['knn_neighbors'].shape != arrays['knn_similarities'].shape or arrays['knn_neighbors'].shape[0] != n_items:
        raise AssetError('Graf KNN tidak cocok dengan katalog')
    if len(arrays['hist_ptr']) != n_users+1 or len(arrays['train_ptr']) != n_users+1:
        raise AssetError('History pointers tidak cocok dengan embedding user')
    if int(arrays['hist_ptr'][-1]) != len(arrays['hist_items']):
        raise AssetError('CSR hist_train rusak')
    if int(arrays['train_ptr'][-1]) != len(arrays['train_items']):
        raise AssetError('CSR train chronology rusak')
    arrays['_manifest'] = manifest
    arrays['_n_users'] = n_users
    arrays['_n_items'] = n_items
    return arrays


def source_history(u: int, a: dict, n: int = 6) -> np.ndarray:
    """Last n UNIQUE purchased items in temporal order from verified training chronology."""
    ptr = a['train_ptr']; hist = a['train_items']
    start,end = int(ptr[u]),int(ptr[u+1])
    seen = set(); out=[]
    for item in hist[start:end][::-1]:
        item = int(item)
        if item not in seen:
            seen.add(item);out.append(item)
            if len(out)==n:break
    return np.asarray(out,dtype=np.int32)


def original_knn_source(u: int, a: dict, cap: int = 12) -> np.ndarray:
    """Matches original evenly spaced 12 history source policy, NOT latest12."""
    p=a['hist_ptr'];h=a['hist_items'][int(p[u]):int(p[u+1])]
    if len(h)>cap:
        ix=np.arange(cap,dtype=np.int64)*(len(h)-1)//(cap-1)
        h=h[ix]
    return np.asarray(h,dtype=np.int32)


def knn_prior(items: np.ndarray, a: dict) -> np.ndarray:
    out=np.zeros(a['_n_items'],dtype=np.float32)
    if len(items)==0:return out
    nn=a['knn_neighbors'][items].ravel()
    sims=a['knn_similarities'][items].ravel()
    ok=nn>=0
    if ok.any():np.add.at(out,nn[ok],sims[ok])
    peak=float(out.max())
    if peak>0:out/=np.float32(peak)
    return out


def normalized_z(scores: np.ndarray) -> np.ndarray:
    """Matches notebook: mean/std of unmasked items in float64, then add KNN prior."""
    valid=np.isfinite(scores)
    if valid.sum()<10:raise AssetError('Item yang belum pernah dibeli kurang dari 10')
    mean=np.where(valid,scores,0).sum(dtype=np.float64)/int(valid.sum())
    d=np.where(valid,scores-mean,0)
    sd=np.sqrt((d.astype(np.float64)**2).sum()/int(valid.sum()))
    z=((scores-mean)/max(float(sd),1.e-8)).astype(np.float32)
    z[~valid]=-np.inf
    return z


def top_k(scores: np.ndarray, k: int=10) -> np.ndarray:
    scores=np.asarray(scores)
    ix=np.argpartition(-scores,k-1)[:k]
    # Deterministic tie break: lower item index first
    return ix[np.lexsort((ix,-scores[ix]))].astype(np.int32)


def recommend_all(u: int, season: int, activity: int, a: dict, k: int = 10) -> Dict[str, List[int]]:
    n_users=int(a['_n_users']); n_items=int(a['_n_items'])
    if u<0 or u>=n_users:raise ValueError('user index di luar batas')
    if not (0<=season<4):raise ValueError('season index harus 0..3')
    if activity<0 or activity>=len(a['activity_names']):raise ValueError('activity index tidak dikenal')
    if k<=0 or k>n_items:raise ValueError('Top-K tidak valid')
    # Valid warm-start: history of selected user exists. No fallback to invented profile.
    hp=a['hist_ptr']; start,end=int(hp[u]),int(hp[u+1])
    if end==start:raise ValueError('User tidak punya histori TRAIN: cold-start belum didukung')

    mask=np.asarray(a['hist_items'][start:end],dtype=np.int64)
    item_seasons=np.asarray(a['item_season_mask'])
    item_activities=np.asarray(a['item_activity_code'])
    ws=((item_seasons & (1<<season))!=0).astype(np.float32)
    wa=((activity>0)&(item_activities==activity)).astype(np.float32)

    def pure_scores(prefix: str) -> np.ndarray:
        # Original CA-BPR V5 Joint: P@Q.T+B + gamma*(Es+Ea)@Q.T + contextual rules
        P=np.asarray(a[prefix+'_P'][u], dtype=np.float32)
        Q=a[prefix+'_Q']
        B=np.asarray(a[prefix+'_B'], dtype=np.float32)
        personal=(Q@P).astype(np.float32)
        # frozen shared context vectors from V5 original
        es=np.asarray(a['v5_Es'][season],dtype=np.float32)
        ea=np.asarray(a['v5_Ea'][activity],dtype=np.float32)
        ctx=(np.float32(0.5)*(es+ea))@Q.T
        # Must match original notebook float32 component accumulation order
        s=personal.copy()
        s+=B
        s+=np.asarray(ctx,dtype=np.float32)
        weights=a['v5_weights']
        s+=np.float32(weights[0])*ws
        s+=np.float32(weights[1])*wa
        s[mask]=-np.inf
        return s

    # Pure BPR: NO season, activity, KNN, contextual features
    p=np.asarray(a['bpr_P'][u],dtype=np.float32)
    base=(a['bpr_Q']@p).astype(np.float32)+np.asarray(a['bpr_B'],dtype=np.float32)
    base[mask]=-np.inf
    v5=pure_scores('v5')
    recent=pure_scores('recent')

    source12=original_knn_source(u,a,cap=12)
    original=knn_prior(source12,a)
    src6=source_history(u,a,n=6)
    tail=knn_prior(src6,a) if len(src6) else original

    # Fidelity: z-normalize AFTER masking seen items, then add 8 * KNN prior.
    v5_z=normalized_z(v5)
    rec_z=normalized_z(recent)
    v5_knn=v5_z+np.float32(8.)*original
    rec_knn=rec_z+np.float32(8.)*original
    rec_tail=rec_z+np.float32(8.)*tail
    for s in (v5_knn,rec_knn,rec_tail):s[mask]=-np.inf
    matrix=[base,v5,recent,v5_knn,rec_knn,rec_tail]
    return {model:[int(x) for x in top_k(scores,k)] for model,scores in zip(MODELS,matrix)}
