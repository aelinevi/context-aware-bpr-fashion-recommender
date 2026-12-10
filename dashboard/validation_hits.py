"""Post-ranking hit audit using novel-warm full-validation targets from V4.
No validation targets are passed into the recommender or used for selection.
"""
from pathlib import Path
import numpy as np


class TargetError(ValueError):
    pass


DISPLAY_NAMES = dict(zip(
    ['BPR V4 (baseline)', 'CA-BPR V5 Joint', 'CA-BPR V5 Recent90',
     'V5 Joint + KNN8', 'Recent90 + KNN8', 'Recent90 + KNN8 Tail-6'],
    ['Pure BPR V4', 'CA-BPR V5 Joint', 'CA-BPR Recent90',
     'CA-BPR V5 Joint + KNN8', 'CA-BPR Recent90 + KNN8',
     'CA-BPR Recent90 + KNN8 + Tail-6']))


def read_validation_targets(path, prep_signature, n_users, item_ids, stamp_ns=0):
    """Read only validation CSR, never test targets. Verify source + index mapping.
    stamp_ns is part of the Streamlit cache key, so replacing the file invalidates it.
    """
    if not prep_signature:
        raise TargetError('Signature prepared cache tidak tersedia pada manifest model.')
    with np.load(path, allow_pickle=False) as z:
        if str(z['cache_signature'].item()) != str(prep_signature):
            raise TargetError('Signature cache validasi tidak cocok dengan model.')
        if int(z['n_users'].item()) != int(n_users):
            raise TargetError('Jumlah pengguna cache validasi tidak cocok.')
        cache_ids = np.char.zfill(z['item_ids'].astype(str), 10)
        if not np.array_equal(cache_ids, np.char.zfill(np.asarray(item_ids).astype(str), 10)):
            raise TargetError('Urutan article ID cache validasi berbeda dari model.')
        ptr = z['gt_val_ptr']
        items = z['gt_val_i']
    if (ptr.ndim != 1 or items.ndim != 1 or len(ptr) != n_users + 1
            or ptr.dtype.kind not in 'iu' or items.dtype.kind not in 'iu'
            or ptr[0] != 0 or ptr[-1] != len(items) or np.any(ptr[1:] < ptr[:-1])
            or np.any(items < 0) or np.any(items >= len(item_ids))):
        raise TargetError('CSR ground truth validasi rusak atau indeks tidak valid.')
    return ptr, items


def hit_rows(predictions, targets, item_ids):
    """Count unique recommended targets; retain ranking order for matching IDs."""
    target_set = {int(i) for i in targets}
    if not target_set:
        return []  # No eligible observations, not zero accuracy.
    rows = []
    for model, ranking in predictions.items():
        ranked = list(dict.fromkeys(int(i) for i in ranking[:10]))
        if len(ranked) != 10 or any(i < 0 or i >= len(item_ids) for i in ranked):
            raise TargetError(f'Top-10 {model} tidak berisi 10 indeks unik yang valid.')
        hits = [i for i in ranked if i in target_set]
        rows.append({'Model': DISPLAY_NAMES.get(model, model),
                     'Target validasi': len(target_set),
                     'Hit@10 (produk)': len(hits),
                     'Target tidak ditemukan': len(target_set) - len(hits),
                     'Article ID yang berhasil ditebak': ', '.join(str(item_ids[i]).zfill(10) for i in hits) or '—'})
    return rows


def load_user_targets(assets, user_idx, read_targets=read_validation_targets):
    """Return the selected user's unique novel-warm validation item indices."""
    manifest = assets['_manifest']
    path = Path(manifest['checkpoint_sources']['cache']).expanduser()
    n_users = int(assets['_n_users'])
    u = int(user_idx)
    if not 0 <= u < n_users:
        raise TargetError('User index di luar range.')
    ptr, items = read_targets(str(path), manifest['signatures']['prep'], n_users,
                              assets['item_ids'], path.stat().st_mtime_ns)
    targets = tuple(dict.fromkeys(int(i) for i in items[ptr[u]:ptr[u+1]]))
    hp = assets['hist_ptr']
    seen = assets['hist_items'][hp[u]:hp[u+1]]
    if np.intersect1d(targets, seen).size:
        raise TargetError('Target validasi bertumpang tindih dengan histori TRAIN.')
    return targets


def render_validation_hits(predictions, assets, user_idx, season_ix, activity_ix):
    """Place immediately after existing overlap table in Model Comparison."""
    import pandas as pd
    import streamlit as st
    st.markdown('##### Produk yang berhasil direkomendasikan (Hit@10)')
    st.caption('Ground truth: produk unik warm yang dibeli pengguna pada validasi '
               '7 Mei–4 Juli 2020 dan belum dibeli pada TRAIN. Hit dihitung dari '
               'irisan Top-10 dengan target tersebut, bukan dari overlap dengan baseline.')
    try:
        cached_read = st.cache_data(show_spinner=False)(read_validation_targets)
        u = int(user_idx)
        targets = load_user_targets(assets, u, cached_read)
        rows = hit_rows(predictions, targets, assets['item_ids'])
    except (OSError, KeyError, ValueError, IndexError, TypeError) as e:
        st.warning(f'Hit@10 belum dapat dihitung: {e}. Periksa lokasi cache V4 dan manifest model.')
        return
    if not rows:
        st.info('Pengguna ini tidak memiliki target novel warm pada periode validasi. '
                'Hit@10 tidak dapat dievaluasi; pilih pengguna lain.')
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if int(season_ix) == 0 and int(activity_ix) == int(assets['val_activity'][u]):
        st.caption('Konteks Spring dan aktivitas dominan TRAIN sesuai protokol full validation. '
                   'Ini hasil satu pengguna, bukan rata-rata cohort TA.')
    else:
        st.caption('Konteks manual: perbandingan dengan target full validation bersifat '
                   'simulasi, bukan evaluasi akurasi per musim atau hasil cohort TA. '
                   'Untuk konteks full validation, pilih Spring dan aktivitas dominan TRAIN.')
