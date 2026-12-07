import os

# Ustawienia środowiskowe przed importem numpy / pymc / scipy
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
import time
import unittest
from pathlib import Path

KATALOG_SRC = Path(__file__).resolve().parent
KATALOG_GLOWNY = KATALOG_SRC.parent

if str(KATALOG_SRC) not in sys.path:
    sys.path.insert(0, str(KATALOG_SRC))

from etap1_eda import uruchom_eda
from etap2_laczenie import uruchom_etap2
from etap3_uran_nachylenia import uruchom_etap3
from etap4_predycja_ocena import uruchom_etap4
from etap6_przestrzenny import uruchom_etap6
from etap8_gp_decyzje import uruchom_etap8

def rozwiaz_sciezke(sciezka_str: str) -> Path:
    """Szuka ścieżki względem bieżącego katalogu roboczego lub katalogu głównego projektu."""
    p = Path(sciezka_str)
    if p.exists():
        return p.resolve()
    p_root = KATALOG_GLOWNY / sciezka_str
    if p_root.exists():
        return p_root.resolve()
    return p


def uruchom_testy_automatyczne() -> None:
    """Uruchamia testy jednostkowe z katalogu tests/ (lub src/)."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    katalog_tests = KATALOG_GLOWNY / "tests"
    for katalog in (katalog_tests, KATALOG_SRC):
        if katalog.is_dir():
            suite.addTests(loader.discover(str(katalog), pattern="test_*.py"))

    runner = unittest.TextTestRunner(verbosity=2)
    wynik = runner.run(suite)
    if not wynik.wasSuccessful():
        raise SystemExit("Testy automatyczne nie powiodły się — przerwano wykonywanie potoku.")


def parsuj_argumenty() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Projekt 4 (PyMC): Modele hierarchiczne i przestrzenne stężenia radonu."
    )
    parser.add_argument(
        "zestaw",
        nargs="?",
        default="data/zestawy/k05",
        help="Ścieżka do katalogu zestawu danych (domyślnie: 'data/zestawy/k05').",
    )
    parser.add_argument(
        "--model",
        default="M3",
        choices=["M3", "M4"],
        help="Model wybrany po Etapie 3 do oceny w Etapie 4 (domyślnie: M3).",
    )
    parser.add_argument(
        "--etapy",
        nargs="+",
        default=["1", "2", "3", "4", "6", "8"],
        choices=["1", "2", "3", "4", "6", "8"],
        help="Lista etapów do uruchomienia (np. '--etapy 1 2 3 4 6 8' lub '--etapy 8').",
    )
    parser.add_argument(
        "--wyniki-dir",
        default=str(KATALOG_GLOWNY / "wyniki"),
        help="Główny katalog wyjściowy (domyślnie: '<projekt>/wyniki').",
    )
    parser.add_argument(
        "--testy",
        action="store_true",
        help="Uruchom testy automatyczne przed rozpoczęciem obliczeń.",
    )
    return parser.parse_args()


def main() -> None:
    args = parsuj_argumenty()
    t_start = time.perf_counter()

    if args.testy:
        print(">>> Uruchamianie testów automatycznych...")
        uruchom_testy_automatyczne()

    sciezka_zestawu = rozwiaz_sciezke(args.zestaw)
    if not sciezka_zestawu.is_dir():
        raise FileNotFoundError(
            f"Katalog zestawu nie istnieje: '{sciezka_zestawu}'. "
            "Sprawdź ścieżkę (np. 'data/zestawy/k05' lub 'data/przyklad')."
        )

    nazwa_zestawu = sciezka_zestawu.name
    baza_wynikow = Path(args.wyniki_dir) / nazwa_zestawu
    dir_etap1 = baza_wynikow / "etap1"
    dir_etap2 = baza_wynikow / "etap2"
    dir_etap3 = baza_wynikow / "etap3"
    dir_etap4 = baza_wynikow / "etap4"
    dir_etap6 = baza_wynikow / "etap6"
    dir_etap8 = baza_wynikow / "etap8"

    etapy = set(args.etapy)

    if "1" in etapy:
        print("\n" + "#" * 84)
        print(f"ETAP 1: Walidacja i eksploracja danych ({nazwa_zestawu})")
        print("#" * 84)
        uruchom_eda(sciezka_zestawu, katalog_wyjsciowy=dir_etap1)

    if "2" in etapy:
        print("\n" + "#" * 84)
        print(f"ETAP 2: Strategie łączenia M0–M2 i diagnostyka parametryzacji ({nazwa_zestawu})")
        print("#" * 84)
        uruchom_etap2(sciezka_zestawu, katalog_wyjsciowy=dir_etap2)

    if "3" in etapy:
        print("\n" + "#" * 84)
        print(f"ETAP 3: Uran (M3), zmienne nachylenia (M4) i porównanie LOO ({nazwa_zestawu})")
        print("#" * 84)
        uruchom_etap3(
            sciezka_zestawu,
            katalog_etap2=dir_etap2,
            katalog_wyjsciowy=dir_etap3,
        )

    if "4" in etapy:
        print("\n" + "#" * 84)
        print(f"ETAP 4: Kontrola predykcyjna i ocena na test.csv ({nazwa_zestawu}, model {args.model})")
        print("#" * 84)
        uruchom_etap4(
            sciezka_zestawu,
            wybrany_model=args.model,
            katalog_etap2=dir_etap2,
            katalog_etap3=dir_etap3,
            katalog_wyjsciowy=dir_etap4,
        )

    if "6" in etapy:
        print("\n" + "#" * 84)
        print(f"ETAP 6: Sąsiedztwo, indeks Morana, BYM2 i zakłócenie przestrzenne ({nazwa_zestawu})")
        print("#" * 84)
        uruchom_etap6(
            sciezka_zestawu,
            katalog_etap2=dir_etap2,
            katalog_etap3=dir_etap3,
            katalog_wyjsciowy=dir_etap6,
        )

    czas_calkowity = time.perf_counter() - t_start
    print("\n" + "=" * 84)
    print(f"ZAKOŃCZONO CAŁY POTOK DLA ZESTAWU '{nazwa_zestawu}' W CZASIE {czas_calkowity:.1f} s.")
    print(f"Wszystkie wyniki, wykresy i mapy zapisano w: {baza_wynikow.resolve()}")
    print("=" * 84)

    if "8" in etapy:
        print("\n" + "#" * 84)
        print(f"ETAP 8: Proces gaussowski (M6), 5-krotna CV i analiza decyzji ({nazwa_zestawu})")
        print("#" * 84)
        uruchom_etap8(
            sciezka_zestawu,
            katalog_etap2=dir_etap2,
            katalog_etap3=dir_etap3,
            katalog_etap6=dir_etap6,
            katalog_wyjsciowy=dir_etap8,
        )

if __name__ == "__main__":
    main()