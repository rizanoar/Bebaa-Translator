"""Tes deteksi tabel/daftar isi berbasis STRUKTUR BARIS.

Regresi yang dijaga: 12 halaman prosa Midden-Sumatra (88, 112, 133, ...)
dulu dianggap tabel karena kata Belanda umum 'aantal'/'hoogte' dihitung
sebagai kata kunci → terjemahannya hilang dari EPUB.
"""
import os
import pathlib
import subprocess

import pytest

from conftest import load_runner_block

BLOK_AWAL = 'TOC_TITLE_RE = re.compile'
BLOK_AKHIR = '_stop = False'


def _struktur_ns(muat_pdf=None):
    """Muat fungsi statistik baris + regex judul daftar dari runner.py."""
    return load_runner_block(
        BLOK_AWAL, BLOK_AKHIR,
        {'re': __import__('re'), 'subprocess': subprocess,
         'pathlib': pathlib, 'PDF': muat_pdf})


def test_baris_daftar_isi_bernomor_terdeteksi():
    ns = _struktur_ns()
    toc = ("ZEVENDE HOOFDSTUK.\n"
           "Tusschen de Marnoen en de Koeantan            Blz.   186.\n"
           "ACHTSTE HOOFDSTUK.\n"
           "In de benedenlanden van Djambi                Blz.   227.\n"
           "NEGENDE HOOFDSTUK.\n"
           "De Batang Hari                                Blz.   260.\n"
           "TIENDE HOOFDSTUK.\n"
           "Terugreis                                     Blz.   300.\n")
    st = ns['struktur_baris'](toc)
    assert st['bernomor'] >= 4
    assert ns['tabel_dari_struktur'](st) is True


def test_baris_tabel_angka_padat_terdeteksi():
    ns = _struktur_ns()
    tabel = ("Stasiun        Jan  Feb  Mar  Apr\n"
             "Padang         12   14   9    21\n"
             "Bukittinggi    8    11   13   17\n"
             "Solok          5    7    6    9\n"
             "Payakumbuh     3    4    5    6\n"
             "Batusangkar    2    3    4    5\n"
             "Sijunjung      1    2    3    4\n")
    st = ns['struktur_baris'](tabel)
    assert ns['tabel_dari_struktur'](st) is True


def test_prosa_panjang_bukan_tabel():
    ns = _struktur_ns()
    prosa = ("Zoo had ik mij van mijn plichten gekweten en was gereed om de\n"
             "reis naar Rantau Ikir te aanvaarden, toen de koeli's bij mij\n"
             "kwamen, om mij mede te deelen dat zij met Radja di Sambah en\n"
             "zijn gevolg wilden terugkeeren. Ik herinnerde hen eraan dat\n"
             "wij een contract hadden gesloten voor de geheele reis en dat\n"
             "zij zich daaraan moesten houden. Zij antwoordden dat zij den\n"
             "tocht niet konden volhouden zonder meer voedsel en betaalsom.\n")
    st = ns['struktur_baris'](prosa)
    assert st['bernomor'] == 0
    assert st['padat'] == 0
    assert ns['tabel_dari_struktur'](st) is False


def test_kata_umum_belanda_tidak_menandai_prosa():
    """'aantal'/'hoogte' muncul di prosa; dulu memicu deteksi tabel."""
    ns = _struktur_ns()
    ns['TABLE_KEYWORDS'] = ['tabel', 'statistik', 'cahaya']
    prosa = "\n".join(
        ["Het aantal kinderen dat ik van kralen voorzag was groot en de",
         "hoogte van de huizen was gering, zoodat men er niet in kon staan",
         "De vrouwen sleepen de aarde met groote houten borden weg en de",
         "dijken werden op nieuw opgeworpen op de plaatsen waar zij waren",
         "weggespoeld. Nadat de rijst was uitgetrokken en de grond geëffend",
         "kon men op nieuw planten. Bij het oversteken van de rivier zagen",
         "wij hoe de stroom in de verte naar het noorden zich voortzette"])
    assert ns['looks_like_table_or_toc'](prosa) is False


def test_judul_daftar_hanya_dicek_di_baris_atas():
    ns = _struktur_ns()
    atas = "LIJST DER PLATEN.\n\nTegenover Bladz.\n\nPl. I. Kloof van de Arau\n"
    assert ns['judul_daftar_di_atas'](atas) is True
    tengah = ("Kalimat pembuka halaman prosa yang panjang sekali dan berisi\n"
              "beberapa baris narasi. Baru kemudian di tengah halaman muncul\n"
              "kata inhoud als onderdeel van een gewone zin over het boek.\n")
    assert ns['judul_daftar_di_atas'](tengah) is False


def test_minimal_enam_baris_agar_dinilai():
    ns = _struktur_ns()
    st = ns['struktur_baris']("Baris satu\nBaris dua\n12\n")
    assert ns['tabel_dari_struktur'](st) is False
