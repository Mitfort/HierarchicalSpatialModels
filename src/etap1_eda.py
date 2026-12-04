import os

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dane import wczytaj_zestaw


def uruchom_eda(katalog_zestawu: str | Path, katalog_wyjsciowy: str | Path = "wyniki_etap1") -> None:
    zestaw = wczytaj_zestaw(katalog_zestawu)
    out_dir = Path(katalog_wyjsciowy)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_train = zestaw.jako_dataframe_uczace()
    df_test = zestaw.jako_dataframe_testowe()

    wszystkie_hrabstwa = {h.code for h in zestaw.hrabstwa}
    hrabstwa_train = set(df_train["county"].unique())
    hrabstwa_test = set(df_test["county"].unique())

    hrabstwa_tylko_test = hrabstwa_test - hrabstwa_train
    hrabstwa_bez_pomiarow = wszystkie_hrabstwa - (hrabstwa_train | hrabstwa_test)

    domy_test_nowe_hrabstwa = df_test[df_test["county"].isin(hrabstwa_tylko_test)]

    # Rozkład liczby domów uczących n_j w hrabstwach (uwzględniając hrabstwa z n_j = 0)
    zliczenia_train = (
        df_train.groupby("county")
        .size()
        .reindex([h.code for h in zestaw.hrabstwa], fill_value=0)
    )

    n_min = int(zliczenia_train.min())
    n_med = float(zliczenia_train.median())
    n_max = int(zliczenia_train.max())
    n_rowno_1 = int((zliczenia_train == 1).sum())
    n_najwyzej_3 = int((zliczenia_train <= 3).sum())
    n_najwyzej_3_z_danymi = int(((zliczenia_train >= 1) & (zliczenia_train <= 3)).sum())

    # Statystyki wg kondygnacji (dane uczące)
    poziom_ref = zestaw.opis.floor_levels[0]   # piwnica
    poziom_alt = zestaw.opis.floor_levels[1]   # parter
    prog_epa = zestaw.opis.action_level        # 4.0 pCi/L

    odsetek_piwnica = 100.0 * (df_train["floor"] == poziom_ref).mean()

    stat_pietra: dict[str, dict[str, float]] = {}
    for poziom in (poziom_ref, poziom_alt):
        podzbior = df_train[df_train["floor"] == poziom]
        srednia_geom = float(np.exp(podzbior["y"].mean()))
        odsetek_powyzej_4 = float(100.0 * (podzbior["radon"] >= prog_epa).mean())
        stat_pietra[poziom] = {
            "n": int(len(podzbior)),
            "srednia_geom": srednia_geom,
            "odsetek_powyzej_4": odsetek_powyzej_4,
        }

    # Średnie y_j w hrabstwach z danymi uczącymi
    nazwy_hrabstw = {h.code: h.name for h in zestaw.hrabstwa}
    agregacja_hrabstw = (
        df_train.groupby("county")
        .agg(
            n_j=("y", "size"),
            y_bar=("y", "mean"),
            srednia_geom=("y", lambda s: float(np.exp(s.mean()))),
        )
        .reset_index()
    )
    agregacja_hrabstw["name"] = agregacja_hrabstw["county"].map(nazwy_hrabstw)
    agregacja_hrabstw = agregacja_hrabstw.sort_values("y_bar")

    # Raport tekstowy do konsoli
    print("=" * 72)
    print(f"ZESTAW: {katalog_zestawu} | STAN: {zestaw.opis.state_name} ({zestaw.opis.state_code}, FIPS {zestaw.opis.state_fips})")
    if zestaw.opis.meta:
        print(f"META:   {zestaw.opis.meta}")
    print("=" * 72)

    print("\n1. LICZBA DOMÓW:")
    print(f"   - Uczące (dane.csv):               {len(df_train)}")
    print(f"   - Testowe (test.csv):              {len(df_test)}")
    print(f"   - Testowe z nowych hrabstw:        {len(domy_test_nowe_hrabstwa)}")

    print("\n2. LICZBA HRABSTW:")
    print(f"   - Wszystkie w stanie:              {len(wszystkie_hrabstwa)}")
    print(f"   - Z danymi uczącymi:               {len(hrabstwa_train)}")
    print(f"   - Tylko w test.csv:                {len(hrabstwa_tylko_test)}")
    print(f"   - Całkowicie bez pomiarów:         {len(hrabstwa_bez_pomiarow)}")

    print("\n3. ROZKŁAD LICZBY DOMÓW W HRABSTWIE (dane uczące):")
    print(f"   - Minimum (wszystkie hrabstwa):    {n_min}")
    print(f"   - Mediana (wszystkie hrabstwa):    {n_med:.1f}")
    print(f"   - Maksimum:                        {n_max}")
    print(f"   - Hrabstwa z dokładnie 1 domem:    {n_rowno_1}")
    print(f"   - Hrabstwa z <= 3 domami (z 0):    {n_najwyzej_3} (bez 0: {n_najwyzej_3_z_danymi})")

    print("\n4. POMIARY WG KONDYGNACJI (dane uczące):")
    print(f"   - Odsetek pomiarów w '{poziom_ref}': {odsetek_piwnica:.2f}%")
    for poziom, st in stat_pietra.items():
        print(
            f"   - {poziom:<10} (n={st['n']:>4}): "
            f"śr. geometryczna = {st['srednia_geom']:.3f} {zestaw.opis.unit}, "
            f"odsetek R >= {prog_epa} = {st['odsetek_powyzej_4']:.2f}%"
        )

    print("\n5. HRABSTWA ZE SKRAJNYMI ŚREDNIMI y_bar (wśród hrabstw z danymi uczącymi):")
    print("   Najniższe 5 średnich:")
    for _, r in agregacja_hrabstw.head(5).iterrows():
        print(
            f"     {r['county']} ({r['name']:<16}): n_j = {r['n_j']:>3}, "
            f"y_bar = {r['y_bar']:>6.3f}, śr. geom. = {r['srednia_geom']:.2f} {zestaw.opis.unit}"
        )
    print("   Najwyższe 5 średnich:")
    for _, r in agregacja_hrabstw.tail(5).iloc[::-1].iterrows():
        print(
            f"     {r['county']} ({r['name']:<16}): n_j = {r['n_j']:>3}, "
            f"y_bar = {r['y_bar']:>6.3f}, śr. geom. = {r['srednia_geom']:.2f} {zestaw.opis.unit}"
        )

    # Wykres 1: Histogram zmiennej y = log(max(R, min_value))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(df_train["y"].min() - 0.1, df_train["y"].max() + 0.1, 30)
    for poziom, kolor in zip((poziom_ref, poziom_alt), ("#2a78d6", "#eb6834")):
        pod = df_train[df_train["floor"] == poziom]["y"]
        ax.hist(
            pod,
            bins=bins,
            alpha=0.55,
            label=f"{poziom} (n={len(pod)})",
            color=kolor,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axvline(
        np.log(prog_epa),
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Poziom EPA: log({prog_epa}) = {np.log(prog_epa):.2f}",
    )
    ax.set_xlabel(r"$y = \ln \max(R, 0.1)$")
    ax.set_ylabel("Liczba domów")
    ax.set_title(f"Rozkład zlogarytmowanego stężenia radonu y ({zestaw.opis.state_name})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_y.png", dpi=200)
    plt.close(fig)

    # Wykres 2: Średnie y_j w hrabstwach względem liczby domów n_j (oś X logarytmiczna)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        agregacja_hrabstw["n_j"],
        agregacja_hrabstw["y_bar"],
        alpha=0.75,
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.5,
        s=45,
        label="Hrabstwa z danymi uczącymi",
    )
    srednia_ogolna = float(df_train["y"].mean())
    ax.axhline(
        srednia_ogolna,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"Średnia ogólna y = {srednia_ogolna:.2f}",
    )

    # Podpisanie 3 najniższych i 3 najwyższych skrajnych hrabstw
    skrajne = pd.concat([agregacja_hrabstw.head(3), agregacja_hrabstw.tail(3)])
    for _, r in skrajne.iterrows():
        ax.annotate(
            f"{r['name']} (n={int(r['n_j'])})",
            xy=(r["n_j"], r["y_bar"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color="#333333",
        )

    ax.set_xscale("log")
    ax.set_xlabel(r"Liczba zmierzonych domów w hrabstwie $n_j$ (skala logarytmiczna)")
    ax.set_ylabel(r"Średnia w hrabstwie $\overline{y}_j$")
    ax.set_title(f"Średnie stężenie y w hrabstwach względem liczby pomiarów ({zestaw.opis.state_name})")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "srednie_hrabstw_vs_nj.png", dpi=200)
    plt.close(fig)

    print(f"\nZapisano wykresy w katalogu: {out_dir.resolve()}")


if __name__ == "__main__":
    sciezka = sys.argv[1] if len(sys.argv) > 1 else "przyklad"
    uruchom_eda(sciezka)