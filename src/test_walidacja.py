import json
import shutil
import tempfile
import unittest
from pathlib import Path

from dane import BladWalidacjiDanych, wczytaj_zestaw


class TestWalidacjiDanych(unittest.TestCase):
    def setUp(self) -> None:
        self.przyklad_dir = Path("przyklad")
        if not self.przyklad_dir.is_dir():
            self.skipTest("Brak katalogu 'przyklad' w bieżącym katalogu roboczym.")
        self.tmp = Path(tempfile.mkdtemp())
        self.katalog_roboczy = self.tmp / "zestaw"
        shutil.copytree(self.przyklad_dir, self.katalog_roboczy)

    def tearDown(self) -> None:
        if hasattr(self, "tmp") and self.tmp.exists():
            shutil.rmtree(self.tmp)

    def test_poprawny_przyklad_wyniki_kontrolne(self) -> None:
        zestaw = wczytaj_zestaw(self.katalog_roboczy)
        self.assertEqual(len(zestaw.dane_uczace), 703)
        self.assertEqual(len(zestaw.dane_testowe), 216)
        self.assertEqual(len(zestaw.hrabstwa), 87)

        hr_train = {p.county for p in zestaw.dane_uczace}
        hr_test = {p.county for p in zestaw.dane_testowe}
        hr_wszystkie = {h.code for h in zestaw.hrabstwa}

        self.assertEqual(len(hr_train), 75)
        self.assertEqual(len(hr_test - hr_train), 10)
        self.assertEqual(len(hr_wszystkie - (hr_train | hr_test)), 2)

    def test_niepoprawny_json(self) -> None:
        (self.katalog_roboczy / "opis.json").write_text("{niepoprawny_json", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "Niepoprawny format JSON"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_nieznane_pole_w_opis_json(self) -> None:
        p = self.katalog_roboczy / "opis.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["dodatkowe_pole"] = 123
        p.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "Niedozwolone pola"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_za_malo_poziomow_pietra(self) -> None:
        p = self.katalog_roboczy / "opis.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["floor_levels"] = ["piwnica"]
        p.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "co najmniej dwa poziomy"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_zla_liczba_pol_w_csv(self) -> None:
        p = self.katalog_roboczy / "dane.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        lines[2] = lines[2] + ",nadmiarowe_pole"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "wiersz 3.*Zła liczba pól"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_powtorzone_id_miedzy_dane_a_test(self) -> None:
        p_train = self.katalog_roboczy / "dane.csv"
        p_test = self.katalog_roboczy / "test.csv"
        pierwszy_wiersz_train = p_train.read_text(encoding="utf-8").splitlines()[1]
        test_lines = p_test.read_text(encoding="utf-8").splitlines()
        test_lines.append(pierwszy_wiersz_train)
        p_test.write_text("\n".join(test_lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "Powtórzony identyfikator domu"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_ujemne_stezenie_radonu(self) -> None:
        p = self.katalog_roboczy / "dane.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        czesci = lines[1].split(",")
        czesci[-1] = "-1.5"
        lines[1] = ",".join(czesci)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "Ujemne stężenie radonu"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_kod_hrabstwa_spoza_stanu(self) -> None:
        p = self.katalog_roboczy / "hrabstwa.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        lines.append("99999,ObceHrabstwo,-93.0,46.0,1000,1.0")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "spoza stanu"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_niedodatnie_stezenie_uranu(self) -> None:
        p = self.katalog_roboczy / "hrabstwa.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        czesci = lines[1].split(",")
        czesci[-1] = "0.0"
        lines[1] = ",".join(czesci)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "Niedodatnie stężenie uranu"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_sasiedztwo_z_samym_soba(self) -> None:
        p = self.katalog_roboczy / "sasiedztwo.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        pierwszy_kod = lines[1].split(",")[0]
        lines.append(f"{pierwszy_kod},{pierwszy_kod}")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "sąsiaduje z samym sobą"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_powtorzona_para_sasiadow_odwrotnie(self) -> None:
        p = self.katalog_roboczy / "sasiedztwo.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        c1, c2 = lines[1].split(",")
        lines.append(f"{c2},{c1}")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "Powtórzona para sąsiadów"):
            wczytaj_zestaw(self.katalog_roboczy)

    def test_brak_granic_w_geojson(self) -> None:
        p = self.katalog_roboczy / "granice.geojson"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["features"].pop()
        p.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(BladWalidacjiDanych, "Brak granic dla hrabstw"):
            wczytaj_zestaw(self.katalog_roboczy)


if __name__ == "__main__":
    unittest.main(verbosity=2)