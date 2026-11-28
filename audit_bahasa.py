#!/usr/bin/env python3
"""Audit & perbaiki halaman yang terjemahannya bukan Bahasa Indonesia.

Job lama bisa berisi halaman yang LOLOS ke EPUB padahal isinya masih bahasa
Inggris (model membalas bahasa sumber). Skrip ini:
  1. memindai page_*.html memakai detektor yang SAMA dengan runner
     (perbandingan stopword Indonesia vs Inggris, daftar pustaka dikecualikan);
  2. (opsional) menerjemahkan ulang halaman bermasalah lewat pipeline normal;
  3. membangun ulang EPUB.

Pakai:
    python3 audit_bahasa.py <dir-job>              # hanya laporan
    python3 audit_bahasa.py <dir-job> --perbaiki   # terjemahkan ulang

Tanpa --perbaiki tidak ada panggilan LLM dan tidak ada file yang diubah.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

BASE = pathlib.Path(__file__).parent


def _muat_runner():
    """Muat runner.py dengan env dummy (butuh PDF/meta saat impor)."""
    import importlib.util
    import tempfile
    td = tempfile.mkdtemp()
    pdf = os.path.join(td, 'book.pdf')
    open(pdf, 'wb').write(b'%PDF-1.4\n')
    open(os.path.join(td, 'meta.json'), 'w').write('{"title":"dummy"}')
    os.environ.setdefault('PDF', pdf)
    os.environ.setdefault('WORK_DIR', td)
    os.environ.setdefault('BOOK_TITLE', '')
    spec = importlib.util.spec_from_file_location('bt_runner_audit', BASE / 'runner.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _muat_runner()


def teks_halaman(path):
    return re.sub(r'<[^>]+>', ' ', pathlib.Path(path).read_text(errors='replace'))


def pindai(job_dir):
    """Return list (nomor, rasio_en, rasio_id, jumlah_kata) yang dicurigai."""
    hasil = []
    for f in sorted(pathlib.Path(job_dir).glob('page_*.html')):
        txt = teks_halaman(f)
        if len(txt.split()) < 50:
            continue
        if R.looks_untranslated(txt):
            nomor = int(re.search(r'(\d+)', f.stem).group(1))
            hasil.append((nomor, R.english_ratio(txt),
                          R.indonesian_ratio(txt), len(txt.split())))
    return hasil


def perbaiki(job_dir, halaman):
    """Terjemahkan ulang halaman bermasalah memakai pipeline runner."""
    d = pathlib.Path(job_dir)
    for p in halaman:
        (d / f'page_{p:04d}.html').unlink(missing_ok=True)
        # kosongkan cache untuk teks sumber halaman ini agar tidak memakai
        # terjemahan Inggris yang tersimpan
        try:
            R.PDF = d / 'book.pdf'
            R.WORK_DIR = d
            raw, _ = R.extract_text(p)
            R.cache_put(R.strip_running_headers(raw), '')
        except Exception as e:
            print(f'  hal {p}: gagal siapkan ulang ({e})')
    print(f'{len(halaman)} halaman dihapus, menjalankan runner...')

    meta = {}
    mf = d / 'meta.json'
    if mf.exists():
        meta = json.loads(mf.read_text())
    env = os.environ.copy()
    env.update({
        'PDF': str(d / 'book.pdf'),
        'WORK_DIR': str(d),
        'EPUB_PATH': str(d / 'terjemahan.epub'),
        'MAX_PAGE': str(len(list(d.glob('page_*.html'))) + len(halaman)),
        'BOOK_TITLE': meta.get('title') or '',
        'SWEEPS': '2',
    })
    proc = subprocess.run([sys.executable, str(BASE / 'runner.py')], env=env,
                          cwd=str(BASE), capture_output=True, text=True)
    for line in ((proc.stdout or '') + (proc.stderr or '')).splitlines():
        if any(k in line for k in ('SELESAI', 'ERROR', 'bab terdeteksi', 'dipecah')):
            print(' ', line.strip())

    sisa = [h for h in halaman
            if R.looks_untranslated(teks_halaman(d / f'page_{h:04d}.html'))]
    print(f'  berhasil: {len(halaman) - len(sisa)}/{len(halaman)}'
          + (f' — masih bermasalah: {sisa}' if sisa else ''))
    return len(halaman) - len(sisa)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    job = sys.argv[1]
    temuan = pindai(job)
    if not temuan:
        print('Tidak ada halaman yang dicurigai belum diterjemahkan.')
        sys.exit(0)
    print(f'{len(temuan)} halaman dicurigai masih bahasa Inggris:')
    for n, en, idn, w in temuan:
        print(f'  hal {n:>4}: en={en:.0%} id={idn:.0%} ({w} kata)')
    if '--perbaiki' in sys.argv:
        perbaiki(job, [n for n, _, _, _ in temuan])
    else:
        print('\nJalankan ulang dengan --perbaiki untuk menerjemahkan ulang.')
