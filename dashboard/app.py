"""FashionLab editorial UI. Reuses existing scorer, exports, and image resolver."""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
import json, html
import random
from zipfile import BadZipFile
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from engine import MODELS, SEASONS, AssetError, load_assets, recommend_all, source_history
from photos import PhotoResolver, article_id10, find_image_root
from validation_hits import TargetError, hit_rows, read_validation_targets

APP=Path(__file__).resolve().parent
DEFAULT={'project_root':r'E:\TA','image_folder':'','articles_csv':'','export_folder':''}
try:cfg={**DEFAULT,**json.loads((APP/'config.json').read_text(encoding='utf-8'))}
except (OSError,ValueError):cfg=DEFAULT
st.set_page_config(page_title='FashionLab | The personal edit',page_icon='✦',layout='wide',initial_sidebar_state='collapsed')
st.markdown('''<style>
.block-container{max-width:1440px;padding:2.6rem 3.1rem 4rem;} [data-testid="stSidebar"]{border-right:1px solid #ddd3c9;}
h1,h2,h3{font-family:Georgia,'Times New Roman',serif!important;font-weight:400!important;letter-spacing:-.035em!important;color:#28221e!important;}
[data-testid="stMarkdownContainer"] p{line-height:1.55;} .mast{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #d9d0c5;padding:0 0 18px;margin-bottom:25px;gap:15px;flex-wrap:wrap;}
.wordmark{font-family:Georgia,serif;font-size:34px;letter-spacing:-2px;color:#28221e;line-height:1;} .eyebrow{font-size:10px;letter-spacing:.22em;text-transform:uppercase;font-weight:650;color:#765747;}
.hero{background:#e9e0d5;border:1px solid #e1d5c8;padding:32px 26px;min-height:245px;display:flex;flex-direction:column;justify-content:center;margin-bottom:4px;}
.hero h1{font-size:clamp(36px,5vw,70px);line-height:.98;margin:15px 0!important;} .hero p{font-size:14px;color:#5d4d43;max-width:460px;}
.section{border-top:1px solid #d9d0c5;padding:20px 0 12px;margin-top:22px;}.section h2{font-size:34px;margin:5px 0;}.muted{font-size:12px;color:#6c6058;}
.product-rank{font-size:10px;letter-spacing:.15em;color:#765747;font-weight:650;margin-top:6px;}.product-name{font-size:14px;font-weight:600;line-height:1.3;min-height:36px;overflow-wrap:anywhere;}.product-meta{font-size:11px;color:#6c6058;line-height:1.4;min-height:31px;overflow-wrap:anywhere;}
.product-hit{display:inline-block;margin-left:.5em;padding:0 .35em;border:1px solid #d9d0c5;background:#e9e0d5;}
.placeholder{background:#eeeae5;aspect-ratio:3/4;display:flex;align-items:center;justify-content:center;color:#776c62;font-size:12px;text-align:center;}
[data-testid="stImage"] img{border-radius:0!important;} [data-testid="stMetric"]{border-top:1px solid #d9d0c5;padding:10px 0;} [data-testid="stMetricValue"]{font-family:Georgia,serif;font-weight:400;font-size:26px;}
.stButton button,.stDownloadButton button{border-radius:2px!important;} [data-testid="stTabs"] button{font-size:13px;letter-spacing:.035em;} [data-testid="stExpander"]{border-radius:2px;}
@media(max-width:800px){.block-container{padding:2rem 1rem;}.hero{min-height:180px;padding:24px 20px;}.wordmark{font-size:27px;}}
</style>''',unsafe_allow_html=True)

def esc(x):return html.escape(str(x),quote=True)
def clean(x,default=''):
    return str(x) if x is not None and pd.notna(x) and str(x).strip() else default

def section(k,title,desc=''):
    st.markdown(f'<div class="section"><div class="eyebrow">{esc(k)}</div><h2>{esc(title)}</h2><div class="muted">{esc(desc)}</div></div>',unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def cached_assets(folder,stamp):return load_assets(folder)
@st.cache_data(show_spinner=False)
def catalog_load(path,stamp):
    p=Path(path)
    if not p.is_file():return {}
    fields=['article_id','prod_name','product_type_name','product_group_name','colour_group_name','activity','season','detail_desc','index_name']
    cols=pd.read_csv(p,nrows=0).columns.tolist()
    if 'article_id' not in cols:return {}
    tab=pd.read_csv(p,usecols=[c for c in fields if c in cols],dtype={'article_id':str},low_memory=False)
    tab['article_id']=tab['article_id'].map(article_id10)
    return tab.drop_duplicates('article_id',keep='last').set_index('article_id').to_dict(orient='index')
@st.cache_resource(show_spinner=False)
def resolver(folder):return PhotoResolver(folder)
def thumbnail(path, size=(480,640)):
    """Contain rather than crop catalog photos, for consistent cards."""
    if not path:return None
    try:
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            im.thumbnail(size,Image.Resampling.LANCZOS)
            canvas=Image.new('RGB',size,'#eeeae5')
            canvas.paste(im,((size[0]-im.width)//2,(size[1]-im.height)//2))
            out=BytesIO();canvas.save(out,'JPEG',quality=86);return out.getvalue()
    except (OSError,ValueError):return None

@st.cache_data(show_spinner=False,max_entries=400)
def cached_thumb(path,mtime,size):return thumbnail(path,size)

cached_validation_targets = st.cache_data(show_spinner=False, max_entries=1)(read_validation_targets)

def random_user(options, widget_key):
    st.session_state[widget_key] = int(random.choice(options))

# Prefer the known full Hugging Face download over the previously partial images directory.
with st.sidebar:
    st.markdown('### Project settings')
    st.caption('Technical setup · local files')
    root=Path(st.text_input('Folder TA',value=cfg['project_root'])).expanduser()
    export_folder=st.text_input('Folder export model',value=cfg['export_folder'] or str(APP/'models_export'))
    candidates=[root/'articles_final.csv',root/'dataset'/'data'/'articles_final.csv']
    auto_article=next((p for p in candidates if p.is_file()),candidates[0])
    article_path=Path(st.text_input('File articles_final.csv',value=cfg['articles_csv'] or str(auto_article))).expanduser()
    hf=root/'HF_DOWNLOAD'/'data'/'raw'/'images'
    auto_img=Path(cfg['image_folder']) if cfg['image_folder'] else (hf if hf.is_dir() else find_image_root(root) or root/'images')
    img_path=Path(st.text_input('Folder foto H&M',value=str(auto_img))).expanduser()
    st.caption('Foto lokal · tidak memengaruhi ranking')
    if img_path.is_dir():st.success('Folder tersedia')
    else:st.warning('Folder belum tersedia')
    if st.button('Simpan lokasi folder',use_container_width=True):
        try:
            (APP/'config.json').write_text(json.dumps({'project_root':str(root),'image_folder':str(img_path),'articles_csv':str(article_path),'export_folder':export_folder},indent=2),encoding='utf-8');st.success('Lokasi disimpan.')
        except OSError as e:st.error(f'Gagal menyimpan: {e}')
    if st.button('Refresh pembacaan foto',use_container_width=True):
        resolver.clear();cached_thumb.clear();st.rerun()
    st.divider();st.caption('Warm-start only · no retraining · six models')
try:catalog=catalog_load(str(article_path),article_path.stat().st_mtime if article_path.is_file() else 0)
except Exception as e:catalog={};st.warning(f'Metadata gagal dibaca: {e}')
pics=resolver(str(img_path)) if img_path.is_dir() else None

def product(i,rank):
    aid=article_id10(assets['item_ids'][i]); d=catalog.get(aid,{})
    return {'id':aid,'rank':rank,'name':clean(d.get('prod_name'),f'Artikel {aid}'),'type':clean(d.get('product_type_name')),'group':clean(d.get('product_group_name')),'color':clean(d.get('colour_group_name')),'season':clean(d.get('season')),'activity':clean(d.get('activity')),'index':clean(d.get('index_name'))}

def photo(p,size=(360,480)):
    path=pics.find(p['id']) if pics else None
    try: b=cached_thumb(path,Path(path).stat().st_mtime,size) if path else None
    except OSError:b=None
    if b:st.image(b,use_container_width=True)
    else:st.markdown('<div class="placeholder">Photo unavailable</div>',unsafe_allow_html=True)

def card(p, hit=False):
    badge = '<span class="product-hit">HIT</span>' if hit else ''
    photo(p);st.markdown(f'<div class="product-rank">NO. {p["rank"]:02d} / {esc(p["id"])}{badge}</div><div class="product-name">{esc(p["name"])}</div><div class="product-meta">{esc(" · ".join(x for x in (p["type"],p["color"]) if x))}</div>',unsafe_allow_html=True)
    st.caption(' / '.join(x for x in (p['season'],p['activity']) if x) or 'Metadata context tidak tersedia')

def grid(products,n=5,hit_ids=frozenset()):
    for start in range(0,len(products),n):
        cols=st.columns(n,gap='small')
        for col,p in zip(cols,products[start:start+n]):
            with col:card(p, hit=p['id'] in hit_ids)

st.markdown('<div class="mast"><div class="wordmark">fashionlab.</div><div class="eyebrow">The personal edit &nbsp; / &nbsp; H&amp;M research project</div></div>',unsafe_allow_html=True)
try:
    mp=Path(export_folder)/'manifest.json'; assets=cached_assets(str(mp.parent),mp.stat().st_mtime if mp.is_file() else 0);error=None
except (AssetError,OSError,ValueError,KeyError) as e:assets=None;error=str(e)
predictions={}; all_products={}
if assets is not None:
    demo=[int(x) for x in assets['demo_users']]
    validation_error = None
    try:
        manifest = assets['_manifest']
        cache_path = Path(manifest['checkpoint_sources']['cache']).expanduser()
        gt_val_ptr, gt_val_items = cached_validation_targets(
            str(cache_path), manifest['signatures']['prep'], int(assets['_n_users']),
            assets['item_ids'], cache_path.stat().st_mtime_ns,
        )
        validation_users = np.flatnonzero(np.diff(gt_val_ptr) > 0)
    except (OSError, BadZipFile, KeyError, ValueError, IndexError, TypeError) as e:
        validation_error = str(e)
        validation_users = []
    user_idx = None
    st.markdown('<div class="eyebrow">01 / Curate your context</div>',unsafe_allow_html=True)
    u,s,a,m=st.columns([1.25,1,1.45,1.7],gap='medium')
    with u:
        validation_only = st.checkbox('Hanya pengguna dengan ground truth validasi', value=True)
        if validation_only:
            options = validation_users
            user_key = 'validation_user'
            if validation_error is not None:
                st.warning(f'Filter validasi tidak tersedia: {validation_error}')
            elif not len(options):
                st.info('Cache tidak memiliki pengguna dengan target novel warm.')
        else:
            use_demo = st.checkbox('Contoh user warm-start', value=bool(demo), disabled=not demo)
            options = demo if use_demo else range(assets['_n_users'])
            user_key = 'demo_user' if use_demo else 'manual_user'
        st.button('Random User', disabled=not len(options), on_click=random_user,
                  args=(options, user_key))
        if validation_only or use_demo:
            user_idx = st.selectbox('User', options, format_func=lambda x: f'User #{x}',
                                    key=user_key, disabled=not len(options))
        else:
            user_idx = st.number_input('User index', min_value=0, max_value=assets['_n_users']-1,
                                       value=demo[0] if demo else 0, step=1, key=user_key)
        if user_idx is not None and validation_error is None:
            count = int(gt_val_ptr[user_idx+1]) - int(gt_val_ptr[user_idx])
            st.caption(f'Target validasi: {count:,}')
        elif user_idx is not None:
            st.caption('Jumlah target validasi tidak tersedia.')
    with s:season=st.selectbox('Season',SEASONS,index=1)
    with a:
        names=[str(x) for x in assets['activity_names']];default=int(assets['val_activity'][user_idx]) if user_idx is not None else 0;activity_ix=st.selectbox('Activity',list(range(len(names))),format_func=lambda i:names[i],index=default if 0<=default<len(names) else 0,key=f'activity_{user_idx}');activity=names[activity_ix]
    with m:focus=st.selectbox('Model',MODELS,index=5)
    st.caption('Satu user · satu konteks · satu katalog. Baseline tidak menggunakan season/activity.')
    try:
        if user_idx is None:
            raise ValueError('Nonaktifkan filter validasi untuk memilih pengguna.')
        predictions=recommend_all(int(user_idx),SEASONS.index(season),int(activity_ix),assets,k=10)
        all_products={name:[product(i,r) for r,i in enumerate(items,1)] for name,items in predictions.items()};error=None
    except (AssetError,ValueError,IndexError,MemoryError) as e:error=str(e)
else:st.warning('Model belum siap: '+str(error))

if not error and predictions:
    hero_l,hero_r=st.columns([1.2,1.5],gap='small')
    with hero_l:st.markdown(f'<div class="hero"><div class="eyebrow">The {esc(season)} issue / 01</div><h1>Wear your<br>own story.</h1><p>Kurasi personal untuk {esc(activity)}. Temukan sepuluh produk dari model pilihanmu.</p><div class="eyebrow">{esc(focus)}</div></div>',unsafe_allow_html=True)
    with hero_r:
        cols=st.columns(3,gap='small')
        for col,p in zip(cols,all_products[focus][:3]):
            with col:photo(p,(480,640))
else:st.markdown('<div class="hero"><div class="eyebrow">FashionLab / research</div><h1>Wear your own story.</h1><p>Hubungkan checkpoint dan katalog untuk membuka personal edit.</p></div>',unsafe_allow_html=True)

collection,compare,research,diagnostics=st.tabs(['THE COLLECTION','MODEL COMPARISON','RESEARCH LAB','PHOTO CHECK'])
with collection:
    section('02 / The selection','Your personal edit', 'Top-10 asli · urutan ranking tidak diubah karena foto.')
    if error:st.error(str(error))
    else:
        grid(all_products[focus]);st.download_button('Export Top-10 CSV',pd.DataFrame(all_products[focus]).to_csv(index=False).encode('utf-8'),'top10.csv','text/csv',key='download_top10')
        with st.expander('Histori terbaru / sumber Tail-6'):
            grid([product(int(i),r) for r,i in enumerate(source_history(int(user_idx),assets,6),1)],n=3)
with compare:
    section('03 / Model comparison','Six perspectives','Enam ranking untuk input identik. Overlap bukan ukuran akurasi.')
    if error:st.info('Siapkan aset model dahulu.')
    else:
        sets={k:set(v) for k,v in predictions.items()};base=sets[MODELS[0]]
        rows=[{'Model':k,'Overlap vs baseline':len(base & sets[k]),'Produk berbeda':len(sets[k]-base)} for k in MODELS]
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        section('Model comparison', 'Ground truth validasi',
                'Produk unik warm yang dibeli pengguna pada 7 Mei–4 Juli 2020 dan belum pernah dibeli pengguna selama TRAIN.')
        target_ids = set()
        try:
            if validation_error is not None:
                raise ValueError(validation_error)
            targets = tuple(dict.fromkeys(
                int(i) for i in gt_val_items[gt_val_ptr[user_idx]:gt_val_ptr[user_idx+1]]
            ))
            hist_ptr = assets['hist_ptr']
            seen = assets['hist_items'][hist_ptr[user_idx]:hist_ptr[user_idx+1]]
            if np.intersect1d(targets, seen).size:
                raise TargetError('Target validasi bertumpang tindih dengan histori TRAIN.')
            validation_rows = hit_rows(predictions, targets, assets['item_ids'])
        except (OSError, BadZipFile, KeyError, ValueError, IndexError, TypeError) as e:
            st.warning(f'Ground truth validasi tidak dapat dimuat: {e}')
        else:
            if targets:
                target_products = [product(i, rank) for rank, i in enumerate(targets, 1)]
                target_ids = {p['id'] for p in target_products}
                grid(target_products)
                st.markdown('##### Hit@10 per model')
                st.dataframe(pd.DataFrame(validation_rows)[
                    ['Model', 'Target validasi', 'Hit@10 (produk)', 'Target tidak ditemukan']
                ], hide_index=True, use_container_width=True)
                if season != SEASONS[0] or activity_ix != int(assets['val_activity'][user_idx]):
                    st.caption('Hasil untuk konteks pilihan saat ini. Protokol full validation menggunakan Spring dan aktivitas dominan TRAIN.')
            else:
                st.info('Pengguna ini tidak memiliki target novel warm pada periode validasi. Hit@10 tidak dapat dievaluasi.')
        view=st.radio('Tampilan',['All six / editorial rows','Compare two / side by side'],horizontal=True)
        if view.startswith('All'):
            for j,name in enumerate(MODELS,1):
                section(f'EDIT {j:02d}',name,f'{len(sets[name]&base)} / 10 overlap dengan baseline');grid(all_products[name], hit_ids=target_ids)
        else:
            c1,c2=st.columns(2)
            with c1:
                left=st.selectbox('Model kiri',MODELS,index=0);grid(all_products[left],n=2,hit_ids=target_ids)
            with c2:
                right=st.selectbox('Model kanan',MODELS,index=5);grid(all_products[right],n=2,hit_ids=target_ids)
        with st.expander('Overlap matrix & export semua model'):
            st.dataframe(pd.DataFrame([[len(sets[x]&sets[y]) for y in MODELS] for x in MODELS],index=MODELS,columns=MODELS),use_container_width=True)
            rows=[dict(p,model=name) for name in MODELS for p in all_products[name]]
            st.download_button('Export 60 recommendations',pd.DataFrame(rows).to_csv(index=False).encode('utf-8'),'six_models.csv','text/csv')
with research:
    section('04 / Research notes','The methodology','Context-Aware Bayesian Personalized Ranking · warm-start inference')
    if assets is not None and not error:
        r1,r2,r3=st.columns(3)
        r1.metric('Interaksi TRAIN',int(assets['train_ptr'][user_idx+1])-int(assets['train_ptr'][user_idx]));r2.metric('Produk unik TRAIN',int(assets['hist_ptr'][user_idx+1])-int(assets['hist_ptr'][user_idx]));r3.metric('Cutoff eksklusif',assets['_manifest'].get('train_cutoff_exclusive','—'))
    st.markdown('''**Model:** BPR V4 mengabaikan konteks; V5 Joint dan Recent90 menggunakan season/activity; tiga konfigurasi KNN menambah prior dengan bobot 8. Tail-6 mengambil enam produk unik terbaru dari TRAIN. Produk TRAIN yang pernah dibeli dikecualikan.\n\n**Batasan:** cold-start tidak didukung. Dashboard tidak menghitung akurasi tanpa ground truth. Input manual season/activity bukan bukti performa musiman.''')
    with st.expander('Tampilkan CSV hasil evaluasi offline (opsional)'):
        upload=st.file_uploader('Pilih satu CSV evaluasi asli, misalnya 04_BY_SEASON.csv',type=['csv'],key='metrics')
        if upload:
            try:
                df=pd.read_csv(upload);st.caption(f'Sumber: {upload.name}. Tidak digabung otomatis dengan eksperimen lain.');st.dataframe(df,use_container_width=True,hide_index=True)
                model_col=next((c for c in df if c.lower() in ('model','model_name')),None);season_col=next((c for c in df if c.lower() in ('season','eval_season')),None)
                if model_col and season_col:
                    numeric=[c for c in df.select_dtypes('number').columns if any(s in c.lower() for s in ('ndcg','recall','precision','hit','f1','gini','coverage','popularity'))]
                    if numeric:
                        metric=st.selectbox('Metrik',numeric)
                        if not df.duplicated([season_col,model_col]).any():st.bar_chart(df.pivot(index=season_col,columns=model_col,values=metric))
                        else:st.info('Ada beberapa baris per musim/model. Filter atau agregasikan sesuai protokol sebelum membuat grafik.')
            except Exception as e:st.error(f'CSV tidak dapat dibaca: {e}')
    if assets is not None:
        with st.expander('Manifest aset model'):st.json(assets['_manifest'],expanded=False)
with diagnostics:
    section('05 / Catalog utilities','Photo check','Cek folder aktif dan pemetaan ID sepuluh digit.')
    aid=article_id10(st.text_input('Article ID',value='0108775015'));st.code(f'{aid[:3]}/{aid}.jpg');st.caption(str(img_path))
    loc=pics.find(aid) if pics else None
    if loc:
        st.success(f'Foto ditemukan: {loc}');b=thumbnail(loc,(300,400))
        if b:st.image(b,width=240)
        else:st.warning('File ditemukan tetapi tidak dapat dibuka sebagai gambar.')
    else:st.warning('Foto tidak ditemukan. Cek lokasi atau kelengkapan folder.')
    st.caption(f'Metadata katalog: {len(catalog):,} artikel.')
st.markdown('<div class="section"><div class="eyebrow">FashionLab &nbsp; / &nbsp; Personal recommendation research</div><div class="muted">H&amp;M dataset · Academic prototype · Not an official H&amp;M store</div></div>',unsafe_allow_html=True)
