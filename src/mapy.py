import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection


def load_boundaries(sciezka: str | Path) -> dict[str, list[np.ndarray]]:
    """
    Wczytuje plik granice.geojson (FeatureCollection) i zwraca słownik:
      {kod_hrabstwa: [tablica_wspolrzednych_zewnetrznego_obrysu, ...]}
    gdzie każda tablica ma kształt (N, 2) z kolumnami (lon, lat).
    """
    p = Path(sciezka)
    data = json.loads(p.read_text(encoding="utf-8"))

    granice: dict[str, list[np.ndarray]] = {}
    for feat in data.get("features", []):
        feat_id = feat.get("id")
        if feat_id is None:
            feat_id = feat.get("properties", {}).get("county")
        if feat_id is None:
            continue
        kod = str(feat_id).strip()

        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []

        wielokaty: list[np.ndarray] = []
        if gtype == "Polygon" and len(coords) > 0:
            # coords[0] to zewnętrzny brzeg wielokąta
            ring = np.asarray(coords[0], dtype=np.float64)
            if ring.ndim == 2 and len(ring) >= 3:
                wielokaty.append(ring)
        elif gtype == "MultiPolygon":
            for poly in coords:
                if len(poly) > 0:
                    ring = np.asarray(poly[0], dtype=np.float64)
                    if ring.ndim == 2 and len(ring) >= 3:
                        wielokaty.append(ring)

        if wielokaty:
            granice[kod] = wielokaty

    return granice


def _srodek_hrabstwa(wielokaty: list[np.ndarray]) -> tuple[float, float]:
    """Wyznacza punkt reprezentatywny (środek ciężkości największego wielokąta) do postawienia krzyżyka."""
    najwiekszy = max(wielokaty, key=lambda r: len(r))
    x = najwiekszy[:, 0]
    y = najwiekszy[:, 1]

    # Wzór na środek ciężkości wielokąta (shoelace)
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    pole2 = float(np.sum(cross))

    if abs(pole2) > 1e-12:
        cx = float(np.sum((x + x_next) * cross) / (3.0 * pole2))
        cy = float(np.sum((y + y_next) * cross) / (3.0 * pole2))
        return cx, cy

    return float(np.mean(x)), float(np.mean(y))


def draw_map(
    ax: Axes,
    granice: Mapping[str, list[np.ndarray]],
    values: Mapping[str, Any] | Any,
    *,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    center: float | None = None,
    label: str | None = None,
    categories: list[str] | None = None,
    colors: list[str] | None = None,
    mark: Iterable[str] | None = None,
    title: str | None = None,
    na_color: str = "#d3d3d3",
    edge_color: str = "#444444",
    linewidth: float = 0.45,
) -> Axes:
    """
    Rysuje mapę hrabstw na osi matplotlib bez zależności od geopandas.
    Obsługuje mapy ciągłe (z opcją symetrii wokół center=0) oraz mapy kategorii.
    """
    if hasattr(values, "to_dict"):
        wartosci_dict: dict[str, Any] = values.to_dict()
    else:
        wartosci_dict = dict(values)

    # Przygotowanie skali kolorów (kategorie vs skala ciągła)
    domyslne_kolory_kat = [
        "#9a9994",
        "#2a78d6",
        "#eb6834",
        "#2ca02c",
        "#9467bd",
        "#17becf",
    ]

    if categories is not None:
        paleta = colors if colors is not None else domyslne_kolory_kat
        if len(paleta) < len(categories):
            raise ValueError("Lista 'colors' ma mniej elementów niż 'categories'.")
        norm = None
        cmap_obj = None
    else:
        if cmap is None:
            cmap = "RdBu_r" if center is not None else "viridis"
        cmap_obj = plt.get_cmap(cmap)

        liczby = []
        for kod in granice:
            v = wartosci_dict.get(kod)
            if v is not None:
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        liczby.append(fv)
                except (TypeError, ValueError):
                    pass

        if liczby:
            data_min = min(liczby)
            data_max = max(liczby)
        else:
            data_min, data_max = 0.0, 1.0

        if center is not None:
            if vmin is None and vmax is None:
                rozpietosc = max(abs(data_max - center), abs(data_min - center))
                if rozpietosc == 0.0:
                    rozpietosc = 1e-6
                vmin = center - rozpietosc
                vmax = center + rozpietosc
            elif vmin is None:
                vmin = 2.0 * center - float(vmax)
            elif vmax is None:
                vmax = 2.0 * center - float(vmin)
        else:
            if vmin is None:
                vmin = data_min
            if vmax is None:
                vmax = data_max
            if vmin == vmax:
                vmin -= 1e-6
                vmax += 1e-6

        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # Tworzenie łatek Polygon dla wszystkich hrabstw
    latki: list[patches.Polygon] = []
    kolory_wypelnienia: list[Any] = []
    wszystkie_lat: list[float] = []

    for kod, wielokaty in granice.items():
        val = wartosci_dict.get(kod)
        kolor: Any = na_color

        if val is not None:
            if categories is not None:
                try:
                    idx_kat = int(val)
                    if 0 <= idx_kat < len(categories):
                        kolor = paleta[idx_kat]
                except (TypeError, ValueError):
                    pass
            else:
                try:
                    fv = float(val)
                    if math.isfinite(fv) and cmap_obj is not None and norm is not None:
                        kolor = cmap_obj(norm(fv))
                except (TypeError, ValueError):
                    pass

        for ring in wielokaty:
            latki.append(patches.Polygon(ring, closed=True))
            kolory_wypelnienia.append(kolor)
            wszystkie_lat.extend(ring[:, 1].tolist())

    kolekcja = PatchCollection(
        latki,
        facecolors=kolory_wypelnienia,
        edgecolors=edge_color,
        linewidths=linewidth,
        zorder=1,
    )
    ax.add_collection(kolekcja)
    ax.autoscale_view()

    # Korekta proporcji długości do szerokości geograficznej: 1 / cos(lat_0)
    if wszystkie_lat:
        srednia_lat = float(np.mean(wszystkie_lat))
        cos_lat = math.cos(math.radians(srednia_lat))
        if cos_lat > 0.1:
            ax.set_aspect(1.0 / cos_lat)
        else:
            ax.set_aspect("equal")

    # Oznaczenie wybranych hrabstw krzyżykiem (np. bez danych uczących)
    if mark is not None:
        mark_set = {str(c).strip() for c in mark}
        xs, ys = [], []
        for kod in mark_set:
            if kod in granice:
                cx, cy = _srodek_hrabstwa(granice[kod])
                xs.append(cx)
                ys.append(cy)
        if xs:
            ax.scatter(
                xs,
                ys,
                marker="x",
                s=28,
                linewidths=1.2,
                color="black",
                zorder=3,
            )

    # Legenda (dla kategorii) albo pasek kolorów (dla wartości ciągłych)
    if categories is not None:
        uchwyty = [
            patches.Patch(facecolor=paleta[i], edgecolor=edge_color, label=kat)
            for i, kat in enumerate(categories)
        ]
        ax.legend(
            handles=uchwyty,
            loc="best",
            fontsize=8,
            frameon=True,
            framealpha=0.9,
        )
    elif cmap_obj is not None and norm is not None:
        sm = ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        if label:
            cbar.set_label(label)

    if title:
        ax.set_title(title)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    return ax


if __name__ == "__main__":
    # Tryb podglądu opisany w instrukcji: python mapy.py zestawy/k01
    katalog = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("przyklad")
    granice_demo = load_boundaries(katalog / "granice.geojson")

    uran_demo: dict[str, float] = {}
    wszystkie_kody: list[str] = []
    with (katalog / "hrabstwa.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            c = row["county"].strip()
            wszystkie_kody.append(c)
            uran_demo[c] = float(row["uranium"])

    pomiary_train: dict[str, list[float]] = {}
    with (katalog / "dane.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            c = row["county"].strip()
            r = max(float(row["radon"]), 0.1)
            pomiary_train.setdefault(c, []).append(math.log(r))

    kody_test: set[str] = set()
    with (katalog / "test.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kody_test.add(row["county"].strip())

    dostepnosc = {
        c: (0 if c in pomiary_train else (1 if c in kody_test else 2))
        for c in wszystkie_kody
    }
    srednie_y = {c: float(np.mean(vals)) for c, vals in pomiary_train.items()}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    draw_map(
        axes[0],
        granice_demo,
        dostepnosc,
        categories=["dane uczące", "tylko test.csv", "bez pomiarów"],
        colors=["#2a78d6", "#f39c12", "#bdc3c7"],
        title="Dostępność pomiarów",
    )
    draw_map(
        axes[1],
        granice_demo,
        uran_demo,
        cmap="YlOrBr",
        label="uran [ppm]",
        title="Stężenie uranu w glebie",
    )
    draw_map(
        axes[2],
        granice_demo,
        srednie_y,
        cmap="YlOrRd",
        label="średnia y",
        title="Surowe średnie y w hrabstwach",
    )
    fig.tight_layout()
    plt.show()