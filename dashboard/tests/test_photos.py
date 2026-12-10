import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photos import PhotoResolver, article_id10, find_image_root


def test_leading_zero_id():
    assert article_id10(108775015)=='0108775015'
    assert article_id10('108775015.0')=='0108775015'
    assert article_id10('0108775015')=='0108775015'


def test_nested_images(tmp_path):
    images=tmp_path/'data image'
    (images/'010').mkdir(parents=True)
    img=images/'010'/'0108775015.jpg'
    img.write_bytes(b'fake jpg for path resolution test')
    assert find_image_root(tmp_path)==images
    assert PhotoResolver(images).find('108775015')==str(img)
    assert PhotoResolver(tmp_path).find('0108775015')==str(img)
