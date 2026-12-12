"""Tes pemecahan teks sebelum terjemahan.

Regresi yang dijaga: prompt satu halaman penuh (~4.500 char) membuat provider
lambat timeout 180 detik sehingga halaman gagal total; potongan ~1.000 char
selesai. Pemecahan harus TIDAK menghilangkan satu kata pun.
"""
import os
import pathlib
import sys
import tempfile

import pytest

from conftest import load_runner_block

AWAL = 'CHUNK_MAKS_CHAR = 700'
AKHIR = 'def _flag_page'


def _ns(chat_palsu=None):
    return load_runner_block(
        AWAL, AKHIR,
        {'chat': chat_palsu or (lambda *a, **k: 'HASIL'),
         'cache_get': lambda t: None, 'cache_put': lambda *a: None,
         'detect_language': lambda t: 'Dutch',
         'strip_meta_commentary': lambda t: t.strip(),
         'english_ratio': lambda t: 0.0, 'looks_untranslated': lambda t: False,
         '_flag_page': lambda *a: None, 'TEST_FAIL_PAGES': set(),
         'print': print, 're': __import__('re')})


def test_teks_pendek_satu_potongan():
    ns = _ns()
    assert len(ns['potong_teks']('Satu paragraf pendek saja.')) == 1


def test_pemecahan_tidak_menghilangkan_kata():
    ns = _ns()
    paras = [f"Paragraf {i} berisi kalimat yang cukup panjang untuk menguji "
             f"pemecahan teks tanpa kehilangan kata satu pun di halaman ini."
             for i in range(12)]
    teks = '\n\n'.join(paras)
    potongan = ns['potong_teks'](teks, maks=400)
    assert len(potongan) > 1
    assert all(len(x) <= 400 for x in potongan)
    gabung = ' '.join(' '.join(potongan).split())
    assert gabung == ' '.join(teks.split())


def test_paragraf_raksasa_dipecah_per_kalimat():
    ns = _ns()
    teks = ' '.join(f"Kalimat nomor {i} ada di sini." for i in range(200))
    potongan = ns['potong_teks'](teks, maks=300)
    assert len(potongan) > 1
    assert all(len(x) <= 300 for x in potongan)
    assert ' '.join(' '.join(potongan).split()) == ' '.join(teks.split())


def test_terjemah_bertahap_menggabung_semua_potongan():
    panggilan = []

    def chat_palsu(prompt, **kw):
        panggilan.append(prompt)
        return 'TERJEMAHAN'

    ns = _ns(chat_palsu)
    teks = '\n\n'.join(f"Paragraf {i} " + "kata " * 120 for i in range(6))
    hasil = ns['terjemah_bertahap'](teks, 'Dutch', 1)
    assert len(panggilan) > 1, 'teks panjang harus dipecah'
    assert hasil.count('TERJEMAHAN') == len(panggilan)
    for p in panggilan:
        assert len(p) <= 1200 + len(ns['PROMPT_TERJEMAH'].format(lang='Dutch')) + 5


def test_potongan_gagal_dibelah_dua():
    """Satu potongan gagal tidak boleh menggagalkan seluruh halaman."""
    panjang = []

    def chat_palsu(prompt, **kw):
        panjang.append(len(prompt))
        if len(prompt) > 700:
            raise RuntimeError('timeout pada prompt panjang')
        return 'OK'

    ns = _ns(chat_palsu)
    teks = ' '.join('kata' for _ in range(300))
    potongan = ns['potong_teks'](teks, maks=600)
    hasil = ns['_terjemah_potongan'](potongan[0], 'Dutch', 1)
    assert 'OK' in hasil
