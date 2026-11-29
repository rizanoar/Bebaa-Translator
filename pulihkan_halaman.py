#!/usr/bin/env python3
"""Pulihkan page_*.html dari cache terjemahan, tanpa memanggil LLM.

Dipakai kalau halaman terlanjur rusak/terpangkas dan isinya masih ada di
cache.sqlite (kunci = sha1 teks sumber). Menulis ulang halaman dari teks
sumber PDF → bersihkan header → terjemahan cache → HTML baru.

Pakai:
    python3 pulihkan_halaman.py <dir-job>            # semua halaman
    python3 pulihkan_halaman.py <dir-job> 20 21 22   # halaman tertentu

Halaman yang teks sumbernya TIDAK ada di cache akan dilewati (tidak dipanggil
LLM); laporkan jumlahnya agar bisa diputuskan manual.
"""
import json
import os
import pathlib
import re
import sys
from html import escape

BASE = pathlib.Path(__file__).parent


def _muat_runner(job_dir):
    import importlib.util
    job = pathlib.Path(job_dir)
    os.environ['PDF'] = str(job / 'book.pdf')
    os.environ['WORK_DIR'] = str(job)
    mt = job / 'meta.json'
    meta = json.loads(mt.read_text()) if mt.exists() else {}
    os.environ['BOOK_TITLE'] = meta.get('title') or ''
    spec = importlib.util.spec_from_file_location('bt_runner_pulih', BASE / 'runner.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pulihkan(job_dir, halaman=None, verbose=True):
    job = pathlib.Path(job_dir)
    R = _muat_runner(job)
    if halaman is None:
        halaman = [int(re.search(r'(\d+)', f.stem).group(1))
                   for f in sorted(job.glob('page_*.html'))]
    ok = lewat = gagal = 0
    for p in sorted(halaman):
        try:
            raw, _src = R.extract_text(p)
            raw_bersih = R.strip_running_headers(raw)
            # cache disimpan dari teks yang SUDAH dibersihkan
            terjemahan = R.cache_get(raw_bersih) or R.cache_get(raw)
            if not terjemahan:
                lewat += 1
                if verbose:
                    print(f'  hal {p}: teks sumber tidak ada di cache → dilewati')
                continue
            baris = [f'<h2>Halaman {p}</h2>']
            for para in R.merge_ocr_paragraphs(terjemahan).split('\n\n'):
                bersih = R.clean_paragraph_text(para.strip())
                if bersih:
                    baris.append(f'<p>{escape(bersih)}</p>')
            f = job / f'page_{p:04d}.html'
            tmp = f.with_suffix('.tmp')
            tmp.write_text('\n'.join(baris))
            tmp.replace(f)
            ok += 1
        except Exception as e:
            gagal += 1
            if verbose:
                print(f'  hal {p}: gagal ({e})')
    print(f'pulih: {ok} halaman, dilewati: {lewat}, gagal: {gagal}')
    return ok, lewat, gagal


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    nomor = [int(x) for x in sys.argv[2:] if x.isdigit()] or None
    pulihkan(sys.argv[1], nomor)
