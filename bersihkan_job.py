#!/usr/bin/env python3
"""Bersihkan job yang sudah selesai dari sampah header/footer & watermark.

Job lama (sebelum perbaikan) menyimpan paragraf sampah di page_*.html:
URL penerbit, simbol '●', nomor halaman telanjang, dan watermark yang
menyusup ke tengah paragraf. Skrip ini membuangnya lalu (opsional)
membangun ulang EPUB — TANPA memanggil LLM.

Pakai:
    python3 bersihkan_job.py <dir-job> [--rebuild]

Aman diulang (idempoten). Paragraf yang mengandung kata biasa tidak dibuang.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

BASE = pathlib.Path(__file__).parent

# Pembersih paragraf dipakai bersama dengan runner (satu sumber kebenaran).
# runner.py butuh env PDF/WORK_DIR saat diimpor — set ke nilai dummy dulu.
def _muat_pembersih():
    import importlib.util
    import tempfile
    td = tempfile.mkdtemp()
    pdf = os.path.join(td, 'book.pdf')
    if not os.path.exists(pdf):
        open(pdf, 'wb').write(b'%PDF-1.4\n')
    open(os.path.join(td, 'meta.json'), 'w').write('{"title":"dummy"}')
    os.environ.setdefault('PDF', pdf)
    os.environ.setdefault('WORK_DIR', td)
    os.environ.setdefault('BOOK_TITLE', '')
    spec = importlib.util.spec_from_file_location('bt_runner_clean', BASE / 'runner.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _muat_pembersih()


def bersihkan_html(html):
    """Bersihkan semua <p> satu halaman. Return (html_baru, jumlah_dibuang)."""
    dibuang = 0
    # Daftar pustaka / daftar singkatan: entri diawali inisial + titik
    # ('Braddell, Roland. "An Introduction...'), atau penuh sitasi
    # '(Kota: Penerbit, tahun)'. Di halaman seperti ini paragraf pendek berisi
    # nomor halaman itu bagian dari entri, bukan sampah → jangan dibersihkan.
    sitasi = len(re.findall(r'\([A-Z][\w\s.]+:\s*[A-Z][\w\s&.]+,?\s*\d{4}\)', html))
    inisial = len(re.findall(r'<p>\s*[A-Z]\.\s*[A-Z]?\.?\s*[A-Z]', html))
    daftar = sitasi >= 2 or inisial >= 3

    def ganti(m):
        nonlocal dibuang
        isi = re.sub(r'<[^>]+>', '', m.group(1)).strip()
        if not isi:
            return m.group(0)
        # meta-komentar model yang dulu lolos ke EPUB — selalu dibuang,
        # termasuk di halaman daftar pustaka
        dari_meta = R.strip_meta_commentary(isi)
        if dari_meta != isi:
            if not dari_meta:
                dibuang += 1
                return ''
            from html import escape
            return f'<p>{escape(dari_meta)}</p>\n'
        if daftar:
            return m.group(0)     # halaman daftar: jangan sentuh teks entri
        bersih = R.clean_paragraph_text(isi)
        if not bersih:
            dibuang += 1
            return ''
        if bersih != isi:
            from html import escape
            return f'<p>{escape(bersih)}</p>\n'
        return m.group(0)

    baru = re.sub(r'<p[^>]*>(.*?)</p>\s*', ganti, html, flags=re.DOTALL)
    baru = re.sub(r'\n{3,}', '\n\n', baru)
    return baru, dibuang


def bersihkan_job(job_dir, rebuild=False):
    d = pathlib.Path(job_dir)
    if not d.is_dir():
        raise SystemExit(f'bukan direktori job: {d}')
    files = sorted(d.glob('page_*.html'))
    if not files:
        raise SystemExit(f'tidak ada page_*.html di {d}')

    total = tersentuh = 0
    for f in files:
        lama = f.read_text(errors='replace')
        baru, n = bersihkan_html(lama)
        if n or baru != lama:
            tmp = f.with_suffix('.tmp')
            tmp.write_text(baru)
            tmp.replace(f)
            total += n
            tersentuh += 1
    print(f'{d.name}: {total} paragraf dibuang, {tersentuh}/{len(files)} halaman dirapikan')

    if not rebuild:
        return 0

    meta = {}
    mf = d / 'meta.json'
    if mf.exists():
        meta = json.loads(mf.read_text())
    env = os.environ.copy()
    env.update({
        'PDF': str(d / 'book.pdf'),
        'WORK_DIR': str(d),
        'EPUB_PATH': str(d / 'terjemahan.epub'),
        'MAX_PAGE': str(len(files)),
        'BOOK_TITLE': meta.get('title') or '',
    })
    # runner hanya rebuild EPUB karena semua page_*.html sudah ada
    r = subprocess.run([sys.executable, str(BASE / 'runner.py')],
                       env=env, cwd=str(BASE), capture_output=True, text=True)
    for line in ((r.stdout or '') + (r.stderr or '')).splitlines():
        if any(k in line for k in ('SELESAI', 'ERROR', 'BOOK_TITLE')):
            print(' ', line.strip())
    epub = d / 'terjemahan.epub'
    if epub.exists():
        print(f'  EPUB: {epub} ({epub.stat().st_size / 1e6:.2f} MB)')
    else:
        print('  [warn] EPUB tidak terbentuk')
    return r.returncode


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(bersihkan_job(sys.argv[1], rebuild='--rebuild' in sys.argv))
