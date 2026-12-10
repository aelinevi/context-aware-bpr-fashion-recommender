"""Image resolver for Kaggle H&M JPEG directory, with article_id zero padding.
Never modifies model candidate set based on image availability.
"""
from __future__ import annotations
from pathlib import Path
import os

EXTS=('.jpg','.jpeg','.png','.webp')


def article_id10(val: object) -> str:
    raw=str(val).strip()
    if raw.endswith('.0'):raw=raw[:-2]
    if not raw.isdigit():return raw
    return raw.zfill(10)


def find_image_root(root: Path) -> Path | None:
    root=Path(root)
    candidates=[root, root/'images',root/'image',root/'data image',root/'data images',
                root/'dataset'/'data'/'images',root/'dataset'/'images',root/'dataset'/'data image',
                root/'data'/'images',root/'hm_images']
    for p in candidates:
        if not p.is_dir():continue
        if any(x.is_dir() for x in p.iterdir() if x.name[:3].isdigit()):return p
    for p in candidates:
        if p.is_dir() and any(x.is_file() and x.suffix.lower() in EXTS for x in p.iterdir()):return p
    return next((p for p in candidates if p.is_dir() and p.name.lower() in ('images','data image','data images')),None)


class PhotoResolver:
    def __init__(self, root: str | Path):
        self.root=Path(root).expanduser()
        self._index: dict[str,str] | None=None

    def find(self, article_id: object) -> str | None:
        if not self.root.is_dir():return None
        k=article_id10(article_id)
        roots=[self.root, self.root/'images',self.root/'image',self.root/'data image',self.root/'data images']
        for base in roots:
            for ext in EXTS:
                for p in (base/k[:3]/(k+ext),base/(k+ext)):
                    if p.is_file():return str(p)
        if self._index is None:
            idx={}
            # Last resort: scan once for unusual nested subfolder layout.
            for base, _, files in os.walk(self.root):
                for f in files:
                    stem,ext=os.path.splitext(f)
                    if ext.lower() in EXTS:
                        norm=article_id10(stem)
                        if norm.isdigit() and len(norm)==10:
                            idx.setdefault(norm,os.path.join(base,f))
            self._index=idx
        return self._index.get(k)
