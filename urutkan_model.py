#!/usr/bin/env python3
"""Uji model chain & susun ulang berdasarkan hasil nyata.

Model yang mati (404/410/503/timeout) tetap disimpan di bagian bawah chain
supaya bisa dicoba lagi nanti, tapi tidak lagi menghabiskan waktu retry di
setiap halaman.

Pakai:
    python3 urutkan_model.py <job-dir>          # hanya uji & laporkan
    python3 urutkan_model.py <job-dir> --simpan # tulis ulang chain di config

Uji dilakukan langsung ke isi config/providers.json (bukan job), job-dir
hanya dipakai untuk memuat runner dengan env yang valid.
"""
import json
import os
import pathlib
import sys
import time

BASE = pathlib.Path(__file__).parent

# Urutan prioritas untuk penerjemahan buku: model cepat & hemat lebih dulu,
# model besar di belakang sebagai cadangan kualitas.
PRIORITAS = (
    'gemini/', 'cf/@cf/meta/llama-3.3', 'cf/@cf/meta/llama-3.1-70b',
    'cf/@cf/qwen', 'cf/@cf/mistralai', 'cf/@cf/meta/llama-3.1-8b',
    'cf/@cf/meta/llama-3.2-3b', 'Hermesbebaa',
)


def _muat(job_dir):
    import importlib.util
    job = pathlib.Path(job_dir)
    os.environ.setdefault('PDF', str(job / 'book.pdf'))
    os.environ.setdefault('WORK_DIR', str(job))
    mt = job / 'meta.json'
    meta = json.loads(mt.read_text()) if mt.exists() else {}
    os.environ.setdefault('BOOK_TITLE', meta.get('title') or '')
    sys.path.insert(0, str(BASE))
    import translate as T
    return T


def uji(T, p, model, timeout=8):
    """Return (hidup: bool, keterangan: str)."""
    try:
        # panggil langsung tanpa retry berlapis agar cepat
        out, fin = T._call_openai(p, model, 'Reply with exactly: ok', None, 8)
        if out:
            return True, fin or 'ok'
        return False, f'kosong (finish={fin})'
    except Exception as e:
        return False, f'{type(e).__name__}: {str(e)[:60]}'


def urutkan(T, providers, simpan=False):
    laporan = []
    for p in providers:
        if not p.get('enabled', True):
            continue
        models = list(p.get('models') or [])
        hidup, mati = [], []
        for m in models:
            ok, ket = uji(T, p, m)
            (hidup if ok else mati).append((m, ket))
            print(f"  {'OK  ' if ok else 'MATI'} {m:42s} {ket}")
        # urutkan model hidup sesuai prioritas penerjemahan
        def kunci(item):
            m = item[0]
            for i, pref in enumerate(PRIORITAS):
                if m.startswith(pref):
                    return (i, m)
            return (len(PRIORITAS), m)
        hidup.sort(key=kunci)
        baru = [m for m, _ in hidup] + [m for m, _ in mati]
        laporan.append({'provider': p.get('name'), 'hidup': len(hidup),
                        'mati': len(mati), 'chain_baru': baru})
        if simpan:
            p['models'] = baru
    print()
    for l in laporan:
        print(f"{l['provider']}: {l['hidup']} hidup, {l['mati']} mati")
        for i, m in enumerate(l['chain_baru'][:12], 1):
            print(f"   {i:2d}. {m}")
    if simpan:
        T.save_config({'providers': providers})
        print('\nchain disimpan ke config')
    return laporan


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    T = _muat(sys.argv[1])
    cfg = T.load_config(force=True) or {'providers': []}
    urutkan(T, cfg.get('providers') or [], simpan='--simpan' in sys.argv)
