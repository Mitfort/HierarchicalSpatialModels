import os

# Ustawienia środowiskowe zalecane w instrukcji przed importem numpy
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class BladWalidacjiDanych(ValueError):
    """Wyjątek zgłaszany przy wykryciu błędu formatu lub spójności danych wejściowych."""


@dataclass(frozen=True)
class OpisZestawu:
    state_code: str
    state_name: str
    state_fips: str
    unit: str
    min_value: float
    action_level: float
    floor_levels: tuple[str, ...]
    meta: dict[str, Any] | None = None


@dataclass(frozen=True)
class Hrabstwo:
    code: str
    name: str
    lon: float
    lat: float
    area: float
    uranium: float


@dataclass(frozen=True)
class PomiarDomu:
    house_id: int
    county: str
    floor: str
    radon: float


@dataclass
class ZestawRadon:
    opis: OpisZestawu
    hrabstwa: list[Hrabstwo]
    dane_uczace: list[PomiarDomu]
    dane_testowe: list[PomiarDomu]
    sasiedztwo: list[tuple[str, str]]
    granice_ids: set[str]

    def __post_init__(self) -> None:
        self.hrabstwo_po_kodzie: dict[str, Hrabstwo] = {
            h.code: h for h in self.hrabstwa
        }
        self.indeks_hrabstwa: dict[str, int] = {
            h.code: idx for idx, h in enumerate(self.hrabstwa)
        }
        self.floor_to_code: dict[str, int] = {
            poziom: idx for idx, poziom in enumerate(self.opis.floor_levels)
        }

    def przygotuj_dane_modelu(self) -> dict[str, np.ndarray | list[str]]:
        """Zwraca słownik tablic gotowych do użycia w modelach PyMC."""
        counties = [h.code for h in self.hrabstwa]
        county_idx = np.array(
            [self.indeks_hrabstwa[p.county] for p in self.dane_uczace],
            dtype=np.int64,
        )
        floor = np.array(
            [self.floor_to_code[p.floor] for p in self.dane_uczace],
            dtype=np.int64,
        )
        radon_raw = np.array([p.radon for p in self.dane_uczace], dtype=np.float64)
        y = np.log(np.maximum(radon_raw, self.opis.min_value))
        u = np.log(np.array([h.uranium for h in self.hrabstwa], dtype=np.float64))

        return {
            "counties": counties,
            "county": county_idx,
            "floor": floor,
            "radon": radon_raw,
            "y": y,
            "u": u,
        }

    def jako_dataframe_uczace(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "id": p.house_id,
                    "county": p.county,
                    "floor": p.floor,
                    "floor_code": self.floor_to_code[p.floor],
                    "radon": p.radon,
                    "y": math.log(max(p.radon, self.opis.min_value)),
                }
                for p in self.dane_uczace
            ]
        )

    def jako_dataframe_testowe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "id": p.house_id,
                    "county": p.county,
                    "floor": p.floor,
                    "floor_code": self.floor_to_code[p.floor],
                    "radon": p.radon,
                    "y": math.log(max(p.radon, self.opis.min_value)),
                }
                for p in self.dane_testowe
            ]
        )


def _parsuj_float(
    wartosc: str, nazwa_pliku: str, nr_wiersza: int, nazwa_kolumny: str
) -> float:
    tekst = wartosc.strip()
    if tekst == "":
        raise BladWalidacjiDanych(
            f"[{nazwa_pliku}, wiersz {nr_wiersza}, kolumna '{nazwa_kolumny}'] Brak wartości."
        )
    try:
        liczba = float(tekst)
    except ValueError as exc:
        raise BladWalidacjiDanych(
            f"[{nazwa_pliku}, wiersz {nr_wiersza}, kolumna '{nazwa_kolumny}'] "
            f"Oczekiwano liczby, otrzymano: '{wartosc}'."
        ) from exc
    if not math.isfinite(liczba):
        raise BladWalidacjiDanych(
            f"[{nazwa_pliku}, wiersz {nr_wiersza}, kolumna '{nazwa_kolumny}'] "
            f"Wartość musi być skończoną liczbą, otrzymano: '{wartosc}'."
        )
    return liczba


def _parsuj_int_dodatni(
    wartosc: str, nazwa_pliku: str, nr_wiersza: int, nazwa_kolumny: str
) -> int:
    tekst = wartosc.strip()
    if tekst == "":
        raise BladWalidacjiDanych(
            f"[{nazwa_pliku}, wiersz {nr_wiersza}, kolumna '{nazwa_kolumny}'] Brak wartości."
        )
    if not tekst.isdigit() or int(tekst) <= 0:
        raise BladWalidacjiDanych(
            f"[{nazwa_pliku}, wiersz {nr_wiersza}, kolumna '{nazwa_kolumny}'] "
            f"Oczekiwano dodatniej liczby całkowitej, otrzymano: '{wartosc}'."
        )
    return int(tekst)


def _wczytaj_opis(sciezka: Path) -> OpisZestawu:
    nazwa = sciezka.name
    if not sciezka.is_file():
        raise BladWalidacjiDanych(f"[{nazwa}] Brak wymaganego pliku.")

    try:
        raw_text = sciezka.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise BladWalidacjiDanych(
            f"[{nazwa}, linia {exc.lineno}, kolumna {exc.colno}] "
            f"Niepoprawny format JSON: {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $] Główny element musi być obiektem JSON."
        )

    dozwolone_pola = {
        "meta",
        "state",
        "unit",
        "min_value",
        "action_level",
        "floor_levels",
    }
    wymagane_pola = {"state", "unit", "min_value", "action_level", "floor_levels"}

    nieznane = set(data.keys()) - dozwolone_pola
    if nieznane:
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $] Niedozwolone pola: {sorted(nieznane)}."
        )

    brakujace = wymagane_pola - set(data.keys())
    if brakujace:
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $] Brakujące wymagane pola: {sorted(brakujace)}."
        )

    meta = data.get("meta")
    if meta is not None and not isinstance(meta, dict):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.meta] Pole 'meta' musi być obiektem JSON."
        )

    state = data["state"]
    if not isinstance(state, dict):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.state] Pole 'state' musi być obiektem JSON."
        )
    wymagane_state = {"code", "name", "fips"}
    if set(state.keys()) != wymagane_state:
        brak = wymagane_state - set(state.keys())
        nadmiar = set(state.keys()) - wymagane_state
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.state] Niepoprawne klucze w 'state' "
            f"(brakujące: {sorted(brak)}, nieznane: {sorted(nadmiar)})."
        )

    for k in ("code", "name", "fips"):
        if not isinstance(state[k], str) or not state[k].strip():
            raise BladWalidacjiDanych(
                f"[{nazwa} -> $.state.{k}] Wartość musi być niepustym napisem."
            )

    fips = state["fips"].strip()
    if len(fips) != 2 or not fips.isdigit():
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.state.fips] Kod FIPS stanu musi być 2-cyfrowym napisem, otrzymano: '{fips}'."
        )

    unit = data["unit"]
    if not isinstance(unit, str) or not unit.strip():
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.unit] Jednostka musi być niepustym napisem."
        )

    min_value = data["min_value"]
    if (
        isinstance(min_value, bool)
        or not isinstance(min_value, (int, float))
        or not math.isfinite(min_value)
        or min_value <= 0
    ):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.min_value] Wartość 'min_value' musi być liczbą dodatnią, otrzymano: {min_value!r}."
        )

    action_level = data["action_level"]
    if (
        isinstance(action_level, bool)
        or not isinstance(action_level, (int, float))
        or not math.isfinite(action_level)
        or action_level <= 0
    ):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.action_level] Wartość 'action_level' musi być liczbą dodatnią, otrzymano: {action_level!r}."
        )

    floor_levels = data["floor_levels"]
    if not isinstance(floor_levels, list):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.floor_levels] Pole 'floor_levels' musi być listą."
        )
    if len(floor_levels) < 2:
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.floor_levels] Wymagane są co najmniej dwa poziomy pięter, podano: {len(floor_levels)}."
        )
    for idx, lvl in enumerate(floor_levels):
        if not isinstance(lvl, str) or not lvl.strip():
            raise BladWalidacjiDanych(
                f"[{nazwa} -> $.floor_levels[{idx}]] Poziom piętra musi być niepustym napisem."
            )
    if len(set(floor_levels)) != len(floor_levels):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.floor_levels] Poziomy pięter nie mogą się powtarzać."
        )

    return OpisZestawu(
        state_code=state["code"].strip(),
        state_name=state["name"].strip(),
        state_fips=fips,
        unit=unit.strip(),
        min_value=float(min_value),
        action_level=float(action_level),
        floor_levels=tuple(floor_levels),
        meta=meta,
    )


def _wczytaj_wiersze_csv(
    sciezka: Path, wymagane_kolumny: set[str]
) -> tuple[list[str], list[tuple[int, list[str]]]]:
    nazwa = sciezka.name
    if not sciezka.is_file():
        raise BladWalidacjiDanych(f"[{nazwa}] Brak wymaganego pliku.")

    with sciezka.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            naglowek = next(reader)
        except StopIteration as exc:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz 1] Plik CSV jest pusty (brak nagłówka)."
            ) from exc

        naglowek_clean = [col.strip() for col in naglowek]
        if len(set(naglowek_clean)) != len(naglowek_clean):
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz 1] Zduplikowane nazwy kolumn w nagłówku: {naglowek_clean}."
            )

        nieznane = set(naglowek_clean) - wymagane_kolumny
        brakujace = wymagane_kolumny - set(naglowek_clean)
        if nieznane or brakujace:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz 1] Niepoprawne kolumny w nagłówku "
                f"(brakujące: {sorted(brakujace)}, nieznane: {sorted(nieznane)})."
            )

        oczekiwana_liczba_pol = len(naglowek_clean)
        wiersze: list[tuple[int, list[str]]] = []
        for row in reader:
            nr_wiersza = reader.line_num
            if len(row) != oczekiwana_liczba_pol:
                raise BladWalidacjiDanych(
                    f"[{nazwa}, wiersz {nr_wiersza}] Zła liczba pól w wierszu: "
                    f"oczekiwano {oczekiwana_liczba_pol}, otrzymano {len(row)}."
                )
            wiersze.append((nr_wiersza, row))

    return naglowek_clean, wiersze


def _wczytaj_hrabstwa(sciezka: Path, opis: OpisZestawu) -> list[Hrabstwo]:
    nazwa = sciezka.name
    wymagane = {"county", "name", "lon", "lat", "area", "uranium"}
    naglowek, wiersze = _wczytaj_wiersze_csv(sciezka, wymagane)
    idx_map = {col: i for i, col in enumerate(naglowek)}

    if not wiersze:
        raise BladWalidacjiDanych(f"[{nazwa}] Brak rekordów hrabstw w pliku.")

    hrabstwa: list[Hrabstwo] = []
    widziane_kody: set[str] = set()

    for nr_wiersza, row in wiersze:
        kod = row[idx_map["county"]].strip()
        if kod == "":
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county'] Brak wartości."
            )
        if len(kod) != 5 or not kod.isdigit():
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county'] "
                f"Kod hrabstwa musi być 5-cyfrowy, otrzymano: '{kod}'."
            )
        if not kod.startswith(opis.state_fips):
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county'] "
                f"Kod hrabstwa '{kod}' jest spoza stanu {opis.state_name} (FIPS '{opis.state_fips}')."
            )
        if kod in widziane_kody:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county'] "
                f"Powtórzony kod hrabstwa: '{kod}'."
            )
        widziane_kody.add(kod)

        nazwa_hr = row[idx_map["name"]].strip()
        if nazwa_hr == "":
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'name'] Brak wartości."
            )

        lon = _parsuj_float(row[idx_map["lon"]], nazwa, nr_wiersza, "lon")
        if not (-180.0 <= lon <= 180.0):
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'lon'] "
                f"Długość geograficzna poza zakresem [-180, 180]: {lon}."
            )

        lat = _parsuj_float(row[idx_map["lat"]], nazwa, nr_wiersza, "lat")
        if not (-90.0 <= lat <= 90.0):
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'lat'] "
                f"Szerokość geograficzna poza zakresem [-90, 90]: {lat}."
            )

        area = _parsuj_float(row[idx_map["area"]], nazwa, nr_wiersza, "area")
        if area <= 0.0:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'area'] "
                f"Powierzchnia hrabstwa musi być dodatnia, otrzymano: {area}."
            )

        uranium = _parsuj_float(row[idx_map["uranium"]], nazwa, nr_wiersza, "uranium")
        if uranium <= 0.0:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'uranium'] "
                f"Niedodatnie stężenie uranu: {uranium}."
            )

        hrabstwa.append(
            Hrabstwo(
                code=kod,
                name=nazwa_hr,
                lon=lon,
                lat=lat,
                area=area,
                uranium=uranium,
            )
        )

    return hrabstwa


def _wczytaj_pomiary(
    sciezka: Path,
    opis: OpisZestawu,
    znane_hrabstwa: set[str],
    widziane_id: set[int],
) -> list[PomiarDomu]:
    nazwa = sciezka.name
    wymagane = {"id", "county", "floor", "radon"}
    naglowek, wiersze = _wczytaj_wiersze_csv(sciezka, wymagane)
    idx_map = {col: i for i, col in enumerate(naglowek)}
    dozwolone_pietra = set(opis.floor_levels)

    pomiary: list[PomiarDomu] = []
    for nr_wiersza, row in wiersze:
        house_id = _parsuj_int_dodatni(row[idx_map["id"]], nazwa, nr_wiersza, "id")
        if house_id in widziane_id:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'id'] "
                f"Powtórzony identyfikator domu: {house_id}."
            )
        widziane_id.add(house_id)

        kod = row[idx_map["county"]].strip()
        if kod == "":
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county'] Brak wartości."
            )
        if kod not in znane_hrabstwa:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county'] "
                f"Nieznany kod hrabstwa: '{kod}'."
            )

        pietro = row[idx_map["floor"]].strip()
        if pietro == "":
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'floor'] Brak wartości."
            )
        if pietro not in dozwolone_pietra:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'floor'] "
                f"Nieznany poziom piętra: '{pietro}' (dozwolone: {list(opis.floor_levels)})."
            )

        radon = _parsuj_float(row[idx_map["radon"]], nazwa, nr_wiersza, "radon")
        if radon < 0.0:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'radon'] "
                f"Ujemne stężenie radonu: {radon}."
            )

        pomiary.append(
            PomiarDomu(
                house_id=house_id,
                county=kod,
                floor=pietro,
                radon=radon,
            )
        )

    return pomiary


def _wczytaj_sasiedztwo(
    sciezka: Path, znane_hrabstwa: set[str]
) -> list[tuple[str, str]]:
    nazwa = sciezka.name
    wymagane = {"county1", "county2"}
    naglowek, wiersze = _wczytaj_wiersze_csv(sciezka, wymagane)
    idx_map = {col: i for i, col in enumerate(naglowek)}

    pary: list[tuple[str, str]] = []
    widziane_pary: set[frozenset[str]] = set()

    for nr_wiersza, row in wiersze:
        c1 = row[idx_map["county1"]].strip()
        if c1 == "":
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county1'] Brak wartości."
            )
        if c1 not in znane_hrabstwa:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county1'] "
                f"Nieznany kod hrabstwa: '{c1}'."
            )

        c2 = row[idx_map["county2"]].strip()
        if c2 == "":
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county2'] Brak wartości."
            )
        if c2 not in znane_hrabstwa:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}, kolumna 'county2'] "
                f"Nieznany kod hrabstwa: '{c2}'."
            )

        if c1 == c2:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}] "
                f"Hrabstwo '{c1}' sąsiaduje z samym sobą."
            )

        para_nieuporzadkowana = frozenset({c1, c2})
        if para_nieuporzadkowana in widziane_pary:
            raise BladWalidacjiDanych(
                f"[{nazwa}, wiersz {nr_wiersza}] "
                f"Powtórzona para sąsiadów: ({c1}, {c2})."
            )
        widziane_pary.add(para_nieuporzadkowana)
        pary.append((c1, c2))

    return pary


def _wczytaj_i_sprawdz_granice(
    sciezka: Path, znane_hrabstwa: set[str]
) -> set[str]:
    nazwa = sciezka.name
    if not sciezka.is_file():
        raise BladWalidacjiDanych(f"[{nazwa}] Brak wymaganego pliku.")

    try:
        data = json.loads(sciezka.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BladWalidacjiDanych(
            f"[{nazwa}, linia {exc.lineno}, kolumna {exc.colno}] "
            f"Niepoprawny format JSON: {exc.msg}"
        ) from exc

    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.type] Oczekiwano obiektu GeoJSON typu 'FeatureCollection'."
        )

    features = data.get("features")
    if not isinstance(features, list):
        raise BladWalidacjiDanych(
            f"[{nazwa} -> $.features] Pole 'features' musi być listą."
        )

    granice_ids: set[str] = set()
    for idx, feat in enumerate(features):
        if not isinstance(feat, dict) or feat.get("type") != "Feature":
            raise BladWalidacjiDanych(
                f"[{nazwa} -> $.features[{idx}]] Element musi być obiektem typu 'Feature'."
            )
        feat_id = feat.get("id")
        if feat_id is None or isinstance(feat_id, bool) or str(feat_id).strip() == "":
            raise BladWalidacjiDanych(
                f"[{nazwa} -> $.features[{idx}].id] Brak poprawnego identyfikatora hrabstwa."
            )
        kod = str(feat_id).strip()

        geom = feat.get("geometry")
        if not isinstance(geom, dict):
            raise BladWalidacjiDanych(
                f"[{nazwa} -> $.features[{idx}].geometry] Brak poprawnej geometrii dla hrabstwa '{kod}'."
            )
        geom_type = geom.get("type")
        coords = geom.get("coordinates")
        if geom_type not in {"Polygon", "MultiPolygon"} or not isinstance(coords, list) or len(coords) == 0:
            raise BladWalidacjiDanych(
                f"[{nazwa} -> $.features[{idx}].geometry] Niepoprawny typ lub współrzędne geometrii dla hrabstwa '{kod}'."
            )
        granice_ids.add(kod)

    brakujace_granice = sorted(znane_hrabstwa - granice_ids)
    if brakujace_granice:
        raise BladWalidacjiDanych(
            f"[{nazwa}] Brak granic dla hrabstw z hrabstwa.csv: {brakujace_granice}."
        )

    return granice_ids


def wczytaj_zestaw(katalog: str | Path) -> ZestawRadon:
    """Wczytuje i waliduje wszystkie 6 plików z katalogu zestawu danych."""
    sciezka_katalogu = Path(katalog)
    if not sciezka_katalogu.is_dir():
        raise BladWalidacjiDanych(f"Katalog zestawu nie istnieje: '{sciezka_katalogu}'.")

    opis = _wczytaj_opis(sciezka_katalogu / "opis.json")
    hrabstwa = _wczytaj_hrabstwa(sciezka_katalogu / "hrabstwa.csv", opis)
    znane_hrabstwa = {h.code for h in hrabstwa}

    widziane_id: set[int] = set()
    dane_uczace = _wczytaj_pomiary(
        sciezka_katalogu / "dane.csv", opis, znane_hrabstwa, widziane_id
    )
    if not dane_uczace:
        raise BladWalidacjiDanych("[dane.csv] Plik z danymi uczącymi nie zawiera żadnych pomiarów.")

    dane_testowe = _wczytaj_pomiary(
        sciezka_katalogu / "test.csv", opis, znane_hrabstwa, widziane_id
    )
    sasiedztwo = _wczytaj_sasiedztwo(
        sciezka_katalogu / "sasiedztwo.csv", znane_hrabstwa
    )
    granice_ids = _wczytaj_i_sprawdz_granice(
        sciezka_katalogu / "granice.geojson", znane_hrabstwa
    )

    return ZestawRadon(
        opis=opis,
        hrabstwa=hrabstwa,
        dane_uczace=dane_uczace,
        dane_testowe=dane_testowe,
        sasiedztwo=sasiedztwo,
        granice_ids=granice_ids,
    )