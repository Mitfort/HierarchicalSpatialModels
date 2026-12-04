import os

# Ustawienia środowiskowe przed importem numpy/pymc/scipy
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import arviz as az
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm

from dane import ZestawRadon, wczytaj_zestaw

try:
    from mapy import draw_map, load_boundaries
except ImportError as exc:
    raise ImportError(
        "Nie znaleziono pliku 'mapy.py'. Skopiuj dołączony do projektu plik 'mapy.py' "
        "do bieżącego katalogu roboczego."
    ) from exc


def podsumuj_probki(probki: np.ndarray) -> tuple[float, float, float]:
    q055, med, q945 = np.quantile(probki, [0.055, 0.5, 0.945])
    return float(med), float(q055), float(q945)


def formatuj_przedzial(probki: np.ndarray, precyzja: int = 3) -> str:
    med, lo, hi = podsumuj_probki(probki)
    return f"{med:.{precyzja}f} [{lo:.{precyzja}f}; {hi:.{precyzja}f}]"


def bezpieczne_summary(idata: az.InferenceData, **kwargs) -> pd.DataFrame:
    try:
        return az.summary(idata, round_to="none", **kwargs)
    except TypeError:
        return az.summary(idata, **kwargs)


def bezpieczne_compare(modele: dict[str, az.InferenceData]) -> pd.DataFrame:
    """Wywołuje az.compare z round_to='none' (zgodne z ArviZ 1.x oraz 0.x)."""
    try:
        return az.compare(modele, round_to="none")
    except TypeError:
        return az.compare(modele)


def zbuduj_macierz_sasiedztwa(zestaw: ZestawRadon) -> np.ndarray:
    """Buduje symetryczną binarną macierz sąsiedztwa W (N x N) w kolejności hrabstwa.csv."""
    n = len(zestaw.hrabstwa)
    W = np.zeros((n, n), dtype=np.float64)
    for c1, c2 in zestaw.sasiedztwo:
        i = zestaw.indeks_hrabstwa[c1]
        j = zestaw.indeks_hrabstwa[c2]
        W[i, j] = 1.0
        W[j, i] = 1.0
    return W


def oblicz_wspolczynnik_skalujacy_bym2(W: np.ndarray) -> float:
    """
    Oblicza współczynnik skalujący s dla modelu BYM2 jako średnią geometryczną
    wariancji brzegowych pseudoodwrotności macierzy Q = D - W.
    """
    n_skladowych, _ = connected_components(W, directed=False)
    if n_skladowych != 1:
        raise ValueError(
            f"Graf sąsiedztwa musi być spójny (wykryto {n_skladowych} składowych)."
        )

    d = W.sum(axis=1)
    Q = np.diag(d) - W
    # hermitian=True poprawnie odcina zerową wartość własną rzędu ~1e-15
    Q_pinv = np.linalg.pinv(Q, hermitian=True)
    wariancje_brzegowe = np.diag(Q_pinv)
    if np.any(wariancje_brzegowe <= 0):
        raise ValueError("Niedodatnie wariancje brzegowe na przekątnej Q+.")

    s = float(np.exp(np.mean(np.log(wariancje_brzegowe))))
    return s


def indeks_morana(x: np.ndarray, W: np.ndarray) -> float:
    """Oblicza indeks autokorelacji przestrzennej Morana I dla wektora x i macierzy W."""
    n = len(x)
    S0 = float(W.sum())
    if S0 <= 0:
        return float("nan")
    z = x - np.mean(x)
    mianownik = float(np.dot(z, z))
    if mianownik <= 0:
        return float("nan")
    licznik = float(z @ W @ z)
    return (n / S0) * (licznik / mianownik)


def test_permutacyjny_morana(
    x: np.ndarray, W: np.ndarray, n_perm: int = 999, seed: int = 2026
) -> dict[str, float]:
    """
    Oblicza I_obs, wartość oczekiwaną E[I] przy braku autokorelacji oraz
    jednostronne p-value z testu permutacyjnego (co najmniej 999 permutacji).
    """
    n = len(x)
    S0 = float(W.sum())
    z = x - np.mean(x)
    mianownik = float(np.dot(z, z))
    I_obs = (n / S0) * float(z @ W @ z) / mianownik
    E_I = -1.0 / (n - 1)

    rng = np.random.default_rng(seed)
    # Wektoryzacja losowania permutacji odchyleń z
    idx_perm = np.argsort(rng.random((n_perm, n)), axis=1)
    Z_perm = z[idx_perm]
    liczniki_perm = np.sum((Z_perm @ W) * Z_perm, axis=1)
    I_perm = (n / S0) * (liczniki_perm / mianownik)

    p_val = float((1 + np.sum(I_perm >= I_obs)) / (1 + n_perm))
    return {
        "I_obs": float(I_obs),
        "E_I": float(E_I),
        "p_value": p_val,
    }


def zbuduj_czysty_icar(dane_mod: dict, W: np.ndarray, s: float) -> pm.Model:
    """Model przestrzenny z czystym rozkładem ICAR (rho = 1), przeskalowany przez sqrt(s)."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        g0 = pm.Normal("g0", 1.0, 1.0)
        g1 = pm.Normal("g1", 0.0, 1.0)
        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_b = pm.HalfNormal("sigma_b", 0.5)
        phi = pm.ICAR("phi", W=W, dims="county")

        b = pm.Deterministic("b", sigma_b * (phi / pt.sqrt(s)), dims="county")
        a = pm.Deterministic("a", g0 + g1 * dane_mod["u"] + b, dims="county")
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def zbuduj_bym2(
    dane_mod: dict, W: np.ndarray, s: float, z_uranem: bool = True
) -> pm.Model:
    """Model M5: BYM2 (ICAR + efekt niezależny theta) z uranem lub bez uranu."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        g0 = pm.Normal("g0", 1.0, 1.0)
        if z_uranem:
            g1 = pm.Normal("g1", 0.0, 1.0)
        beta = pm.Normal("beta", 0.0, 1.0)

        sigma_b = pm.HalfNormal("sigma_b", 0.5)
        rho = pm.Beta("rho", 0.5, 0.5)
        phi = pm.ICAR("phi", W=W, dims="county")
        theta = pm.Normal("theta", 0.0, 1.0, dims="county")

        b = pm.Deterministic(
            "b",
            sigma_b * (pt.sqrt(rho / s) * phi + pt.sqrt(1.0 - rho) * theta),
            dims="county",
        )
        if z_uranem:
            a = pm.Deterministic("a", g0 + g1 * dane_mod["u"] + b, dims="county")
        else:
            a = pm.Deterministic("a", g0 + b, dims="county")

        sigma_y = pm.HalfNormal("sigma_y", 1.0)
        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def loo_po_hrabstwach(
    idata: az.InferenceData, kody_hrabstw_domow: np.ndarray
) -> tuple[az.InferenceData, az.ELPDData]:
    """Sumuje log-wiarygodność domów po hrabstwach i oblicza PSIS-LOO po hrabstwach."""
    ll = idata.log_likelihood["y"].assign_coords(
        county=("house", kody_hrabstw_domow)
    )
    ll_county = xr.Dataset({"y": ll.groupby("county").sum()})
    idata_c = idata.copy()
    try:
        idata_c["log_likelihood"] = xr.DataTree(ll_county)
    except (AttributeError, TypeError):
        idata_c.log_likelihood = ll_county

    loo_res = az.loo(idata_c, pointwise=True)
    return idata_c, loo_res


def sprawdz_diagnostyke(nazwa: str, idata: az.InferenceData) -> None:
    n_div = int(idata.sample_stats["diverging"].sum().to_numpy())
    diag = bezpieczne_summary(idata, kind="diagnostics")
    max_rhat = float(diag["r_hat"].max())
    min_ess_bulk = float(diag["ess_bulk"].min())
    min_ess_tail = float(diag["ess_tail"].min())
    print(
        f"  [{nazwa:<18}] rozbieżności = {n_div}, max R-hat = {max_rhat:.4f}, "
        f"min ESS (bulk/tail) = {min_ess_bulk:.0f} / {min_ess_tail:.0f}"
    )


def narysuj_graf_przyczynowy(out_dir: Path) -> None:
    """Rysuje graf przyczynowy (DAG) do Zadania 6.3 z rozróżnieniem zmiennych zmierzonych i niezmierzonych."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    wezly = {
        "S": (1.5, 3.0, "S: Położenie\ngeograficzne\n(zmierzone)", "#e8f1fa", "#2a78d6", "-"),
        "G": (4.5, 4.8, "G: Budowa geologiczna\n(przepuszczalność gleby)\n[NIEZMIERZONE]", "#fdecea", "#c0392b", "--"),
        "B": (4.5, 1.2, "B: Sposób budowy\ndomów w regionie\n[NIEZMIERZONE]", "#fdecea", "#c0392b", "--"),
        "U": (4.8, 3.0, "U: Uran w glebie\n(średnia hrabstwa)\n(zmierzone)", "#e8f1fa", "#2a78d6", "-"),
        "z": (7.8, 1.2, "z: Piętro pomiaru\n(piwnica / parter)\n(zmierzone)", "#e8f1fa", "#2a78d6", "-"),
        "R": (8.2, 3.2, "R: Stężenie radonu\nw domu\n(zmierzone)", "#e8f8f0", "#1e8449", "-"),
    }

    for kod, (x, y, etykieta, kolor_tla, kolor_ramki, styl_linii) in wezly.items():
        box = patches.FancyBboxPatch(
            (x - 1.15, y - 0.58),
            2.3,
            1.16,
            boxstyle="round,pad=0.12",
            facecolor=kolor_tla,
            edgecolor=kolor_ramki,
            linewidth=1.8,
            linestyle=styl_linii,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(x, y, etykieta, ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=4)

    krawedzie = [
        ("S", "G", "black", 1.4, "-"),
        ("S", "U", "black", 1.4, "-"),
        ("S", "B", "black", 1.4, "-"),
        ("G", "U", "#c0392b", 1.6, "-"),
        ("G", "R", "#c0392b", 1.6, "-"),
        ("B", "R", "#c0392b", 1.6, "-"),
        ("B", "z", "#555555", 1.3, "-"),
        ("z", "R", "black", 1.4, "-"),
        ("U", "R", "#1e8449", 2.6, "-"),
    ]

    for start, koniec, kolor, grubosc, styl in krawedzie:
        x1, y1 = wezly[start][0], wezly[start][1]
        x2, y2 = wezly[koniec][0], wezly[koniec][1]
        dx, dy = x2 - x1, y2 - y1
        dl = np.hypot(dx, dy)
        sx, sy = x1 + 1.15 * (dx / dl), y1 + 0.58 * (dy / dl)
        ex, ey = x2 - 1.15 * (dx / dl), y2 - 0.58 * (dy / dl)

        ax.annotate(
            "",
            xy=(ex, ey),
            xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.7,head_width=0.4",
                color=kolor,
                lw=grubosc,
                ls=styl,
            ),
            zorder=2,
        )

    ax.text(
        6.55,
        3.35,
        "Efekt przyczynowy\n(U -> R)",
        color="#1e8449",
        fontsize=8.5,
        fontweight="bold",
        ha="center",
    )
    ax.set_title(
        "Graf przyczynowy (DAG) dla stężenia radonu i zakłócenia przestrzennego",
        fontsize=11,
        pad=8,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "graf_przyczynowy_dag.png", dpi=200)
    plt.close(fig)


def uruchom_etap6(
    katalog_zestawu: str | Path,
    katalog_etap2: str | Path = "wyniki_etap2",
    katalog_etap3: str | Path = "wyniki_etap3",
    katalog_wyjsciowy: str | Path = "wyniki_etap6",
) -> None:
    zestaw = wczytaj_zestaw(katalog_zestawu)
    dane_mod = zestaw.przygotuj_dane_modelu()
    dir2 = Path(katalog_etap2)
    dir3 = Path(katalog_etap3)
    out_dir = Path(katalog_wyjsciowy)
    out_dir.mkdir(parents=True, exist_ok=True)

    counties = dane_mod["counties"]
    n_counties = len(counties)
    u = dane_mod["u"]

    # Wczytanie dopasowanych modeli M2 i M3 z poprzednich etapów
    idata_m2 = az.from_netcdf(dir2 / "m2_idata.nc")
    idata_m3 = az.from_netcdf(dir3 / "m3_idata.nc")

    # =========================================================================
    # ZADANIE 6.1: Sąsiedztwo i autokorelacja przestrzenna
    # =========================================================================
    print("=" * 82)
    print("ZADANIE 6.1: SĄSIEDZTWO HRABSTW I INDEKS MORANA")
    print("=" * 82)

    W = zbuduj_macierz_sasiedztwa(zestaw)
    n_skladowych, _ = connected_components(W, directed=False)
    stopnie = W.sum(axis=1).astype(int)

    print(f"  - Liczba par sąsiedztwa:          {len(zestaw.sasiedztwo)}")
    print(f"  - Liczba spójnych składowych:     {n_skladowych} ({'graf spójny' if n_skladowych == 1 else 'NIESPÓJNY!'})")
    print(
        f"  - Rozkład liczby sąsiadów:        min = {stopnie.min()}, mediana = {np.median(stopnie):.1f}, "
        f"średnia = {stopnie.mean():.3f}, max = {stopnie.max()}"
    )

    df_train = zestaw.jako_dataframe_uczace()
    df_test = zestaw.jako_dataframe_testowe()
    hr_train_set = set(df_train["county"].unique())
    hr_test_only_set = set(df_test["county"].unique()) - hr_train_set

    maska_train = np.array([c in hr_train_set for c in counties], dtype=bool)
    W_train = W[np.ix_(maska_train, maska_train)]

    # Surowe średnie y_j dla hrabstw z danymi uczącymi
    y_bar_series = df_train.groupby("county")["y"].mean()
    y_bar_train = np.array([y_bar_series[c] for c in np.array(counties)[maska_train]])

    # Średnie a posteriori a_j z M2 oraz reszty z M3 (dla hrabstw z danymi)
    a_m2_samples = idata_m2.posterior["a"].to_numpy().reshape(-1, n_counties)[:, maska_train]
    a_m2_mean = a_m2_samples.mean(axis=0)

    a_m3_samples = idata_m3.posterior["a"].to_numpy().reshape(-1, n_counties)
    g0_m3_samples = idata_m3.posterior["g0"].to_numpy().reshape(-1)
    g1_m3_samples = idata_m3.posterior["g1"].to_numpy().reshape(-1)
    reszty_m3_samples = (
        a_m3_samples - g0_m3_samples[:, None] - g1_m3_samples[:, None] * u[None, :]
    )[:, maska_train]
    reszty_m3_mean = reszty_m3_samples.mean(axis=0)

    # Testy permutacyjne indeksu Morana (999 permutacji)
    moran_u = test_permutacyjny_morana(u, W, n_perm=999, seed=2026)
    moran_ybar = test_permutacyjny_morana(y_bar_train, W_train, n_perm=999, seed=2026)
    moran_a_m2 = test_permutacyjny_morana(a_m2_mean, W_train, n_perm=999, seed=2026)
    moran_reszty_m3 = test_permutacyjny_morana(reszty_m3_mean, W_train, n_perm=999, seed=2026)

    # Rozkład a posteriori indeksu Morana dla M2 i reszt M3
    I_post_m2 = np.array([indeks_morana(s_vec, W_train) for s_vec in a_m2_samples])
    I_post_reszty_m3 = np.array([indeks_morana(s_vec, W_train) for s_vec in reszty_m3_samples])

    print("\n  Wyniki indeksu Morana I (999 permutacji):")
    for etykieta, wynik in [
        ("log(uran) u_j (wszystkie hrabstwa)", moran_u),
        ("Surowe średnie y_bar (hrabstwa z danymi)", moran_ybar),
        ("Średnie a posteriori a_j z M2", moran_a_m2),
        ("Reszty M3 (a_j - g0 - g1*u_j)", moran_reszty_m3),
    ]:
        print(
            f"    - {etykieta:<42}: I = {wynik['I_obs']:>7.4f} "
            f"(E[I] = {wynik['E_I']:>7.4f}, p = {wynik['p_value']:.3f})"
        )
    print(f"    - Rozkład a posteriori I (a_j z M2):          {formatuj_przedzial(I_post_m2, 4)}")
    print(f"    - Rozkład a posteriori I (reszty M3):         {formatuj_przedzial(I_post_reszty_m3, 4)}")

    # Mapy z Zadania 6.1
    granice = load_boundaries(Path(katalog_zestawu) / "granice.geojson")
    bez_danych_uczacych = [c for c in counties if c not in hr_train_set]

    kategorie_hrabstw = pd.Series(
        [
            0 if c in hr_train_set else (1 if c in hr_test_only_set else 2)
            for c in counties
        ],
        index=counties,
    )
    uran_series = pd.Series([h.uranium for h in zestaw.hrabstwa], index=counties)
    reszty_m3_series = pd.Series(
        reszty_m3_mean, index=np.array(counties)[maska_train]
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    draw_map(
        axes[0],
        granice,
        kategorie_hrabstw,
        categories=["dane uczące", "tylko test.csv", "bez pomiarów"],
        colors=["#2a78d6", "#f39c12", "#bdc3c7"],
        title="Dostępność pomiarów w hrabstwach",
    )
    draw_map(
        axes[1],
        granice,
        uran_series,
        cmap="YlOrBr",
        label="uran [ppm]",
        title="Stężenie uranu w glebie [ppm]",
    )
    draw_map(
        axes[2],
        granice,
        reszty_m3_series,
        cmap="RdBu_r",
        center=0,
        label="reszta M3",
        title="Reszty M3 (a_j - g0 - g1*u_j)",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "mapy_6_1_eksploracja.png", dpi=200)
    plt.close(fig)

    # =========================================================================
    # ZADANIE 6.2: Model BYM2 i czysty ICAR
    # =========================================================================
    print("\n" + "=" * 82)
    print("ZADANIE 6.2: MODEL BYM2 I CZYSTY ICAR")
    print("=" * 82)

    s_bym2 = oblicz_wspolczynnik_skalujacy_bym2(W)
    print(f"  - Współczynnik skalujący ICAR s = {s_bym2:.4f}")

    m_icar = zbuduj_czysty_icar(dane_mod, W, s_bym2)
    with m_icar:
        idata_icar = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.95, random_seed=2026, progressbar=False
        )
        pm.compute_log_likelihood(idata_icar)

    m_bym2 = zbuduj_bym2(dane_mod, W, s_bym2, z_uranem=True)
    with m_bym2:
        idata_bym2 = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.95, random_seed=2026, progressbar=False
        )
        pm.compute_log_likelihood(idata_bym2)

    sprawdz_diagnostyke("ICAR (rho=1)", idata_icar)
    sprawdz_diagnostyke("BYM2 (+ uran)", idata_bym2)

    idata_icar.to_netcdf(out_dir / "icar_idata.nc")
    idata_bym2.to_netcdf(out_dir / "bym2_idata.nc")

    rho_bym2 = idata_bym2.posterior["rho"].to_numpy().ravel()
    sigma_b_bym2 = idata_bym2.posterior["sigma_b"].to_numpy().ravel()
    print(f"  - BYM2 rho (a posteriori):        {formatuj_przedzial(rho_bym2, 3)} (a priori Beta(0.5, 0.5): 0.500 [0.008; 0.992])")
    print(f"  - BYM2 sigma_b (a posteriori):    {formatuj_przedzial(sigma_b_bym2, 3)}")

    # Wykres porównujący rozkład a priori i a posteriori parametru rho
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x_grid = np.linspace(0.005, 0.995, 300)
    from scipy.stats import beta as beta_dist
    ax.plot(x_grid, beta_dist.pdf(x_grid, 0.5, 0.5), color="black", linestyle="--", lw=1.5, label="A priori: Beta(0.5, 0.5)")
    ax.hist(rho_bym2, bins=30, density=True, alpha=0.6, color="#2a78d6", edgecolor="black", lw=0.5, label="A posteriori (BYM2)")
    ax.set_xlabel(r"Udział wariancji przestrzennej $\rho$")
    ax.set_ylabel("Gęstość")
    ax.set_title(f"Rozkład a priori i a posteriori parametru rho ({zestaw.opis.state_name})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "bym2_rho_prior_posterior.png", dpi=200)
    plt.close(fig)

    # Porównanie LOO po domach oraz LOO po hrabstwach
    modele_6_2 = {
        "M2": idata_m2,
        "M3": idata_m3,
        "ICAR": idata_icar,
        "BYM2": idata_bym2,
    }
    df_loo_domy = bezpieczne_compare(modele_6_2)
    print("\n  Porównanie LOO po domach:")
    print(df_loo_domy.to_string())
    df_loo_domy.to_csv(out_dir / "loo_domy_6_2.csv")

    kody_domow_train = df_train["county"].to_numpy()
    modele_c = {}
    print("\n  Diagnostyka LOO po hrabstwach (liczba hrabstw z Pareto k > 0.7):")
    for nazwa, idata_m in modele_6_2.items():
        idata_c, loo_c = loo_po_hrabstwach(idata_m, kody_domow_train)
        modele_c[nazwa] = idata_c
        elpd_val = float(getattr(loo_c, "elpd", getattr(loo_c, "elpd_loo", float("nan"))))
        se_val = float(getattr(loo_c, "se", float("nan")))
        n_high_k = int(np.sum(np.asarray(loo_c.pareto_k) > 0.7))
        print(f"    - {nazwa:<6}: elpd_loo = {elpd_val:>8.2f} (SE = {se_val:>5.2f}), hrabstwa z k > 0.7: {n_high_k}")
    df_loo_hrabstwa = bezpieczne_compare(modele_c)
    print("\n  Tabela porównawcza LOO po hrabstwach:")
    print(df_loo_hrabstwa.to_string())
    df_loo_hrabstwa.to_csv(out_dir / "loo_hrabstwa_6_2.csv")

    # Ocena na test.csv (znane i nowe hrabstwa) dla M2, M3, ICAR, BYM2
    from scipy.special import logsumexp
    maska_znane_test = df_test["county"].isin(hr_train_set).to_numpy()
    maska_nowe_test = ~maska_znane_test
    test_county_idx = np.array([zestaw.indeks_hrabstwa[c] for c in df_test["county"]], dtype=np.int64)
    test_floor_idx = df_test["floor_code"].to_numpy(dtype=np.int64)
    y_test = df_test["y"].to_numpy(dtype=np.float64)

    wiersze_test = []
    for nazwa, idata_m in modele_6_2.items():
        a_s = idata_m.posterior["a"].to_numpy().reshape(-1, n_counties)
        beta_s = idata_m.posterior["beta"].to_numpy().reshape(-1)
        sig_s = idata_m.posterior["sigma_y"].to_numpy().reshape(-1)
        mu_t = a_s[:, test_county_idx] + beta_s[:, None] * test_floor_idx[None, :]
        lpd_house = logsumexp(norm.logpdf(y_test[None, :], loc=mu_t, scale=sig_s[:, None]), axis=0) - np.log(len(sig_s))
        wiersze_test.append(
            {
                "model": nazwa,
                "lpd_znane": float(np.mean(lpd_house[maska_znane_test])),
                "lpd_nowe": float(np.mean(lpd_house[maska_nowe_test])),
                "lpd_razem": float(np.mean(lpd_house)),
            }
        )
    df_test_6_2 = pd.DataFrame(wiersze_test)
    print("\n  Średnia log-gęstość predykcyjna na test.csv:")
    print(df_test_6_2.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    df_test_6_2.to_csv(out_dir / "test_lpd_6_2.csv", index=False)

    # 4 Mapy dla modelu BYM2 z Zadania 6.2
    a_bym2_samples = idata_bym2.posterior["a"].to_numpy().reshape(-1, n_counties)
    sigma_y_bym2 = idata_bym2.posterior["sigma_y"].to_numpy().reshape(-1)
    prog_y = np.log(zestaw.opis.action_level)

    geom_piw_bym2 = pd.Series(np.median(np.exp(a_bym2_samples), axis=0), index=counties)
    p_przekr_piw_bym2 = pd.Series(
        np.mean(1.0 - norm.cdf((prog_y - a_bym2_samples) / sigma_y_bym2[:, None]), axis=0),
        index=counties,
    )
    sd_a_bym2 = pd.Series(np.std(a_bym2_samples, axis=0), index=counties)
    roznica_bym2_m3 = pd.Series(
        np.median(a_bym2_samples, axis=0) - np.median(a_m3_samples, axis=0),
        index=counties,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    draw_map(
        axes[0, 0],
        granice,
        geom_piw_bym2,
        cmap="YlOrRd",
        label="pCi/L",
        mark=bez_danych_uczacych,
        title="BYM2: Śr. geometryczna w piwnicy [pCi/L]",
    )
    draw_map(
        axes[0, 1],
        granice,
        p_przekr_piw_bym2,
        cmap="PuRd",
        vmin=0.0,
        vmax=1.0,
        label="P(R > 4 pCi/L)",
        mark=bez_danych_uczacych,
        title="BYM2: P(nowy dom > 4 pCi/L, piwnica)",
    )
    draw_map(
        axes[1, 0],
        granice,
        sd_a_bym2,
        cmap="viridis",
        label="SD(a_j)",
        mark=bez_danych_uczacych,
        title="BYM2: Odchylenie std. a posteriori a_j",
    )
    draw_map(
        axes[1, 1],
        granice,
        roznica_bym2_m3,
        cmap="RdBu_r",
        center=0,
        label="a_BYM2 - a_M3",
        mark=bez_danych_uczacych,
        title="Różnica median a_j (BYM2 - M3)",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "mapy_6_2_bym2.png", dpi=200)
    plt.close(fig)

    # Wykres pokazujący ściąganie małych hrabstw w stronę sąsiadów, a nie średniej stanu
    zliczenia_train = np.bincount(dane_mod["county"], minlength=n_counties)
    reszty_m3_wszystkie = np.median(
        a_m3_samples - g0_m3_samples[:, None] - g1_m3_samples[:, None] * u[None, :],
        axis=0,
    )
    srednia_reszta_sasiadow = (W @ reszty_m3_wszystkie) / np.maximum(W.sum(axis=1), 1.0)
    przesuniecie_bym2_m3 = roznica_bym2_m3.to_numpy()

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    maska_male = zliczenia_train <= 3
    ax.scatter(
        srednia_reszta_sasiadow[~maska_male],
        przesuniecie_bym2_m3[~maska_male],
        color="#95a5a6",
        alpha=0.65,
        s=38,
        label=r"Hrabstwa z $n_j > 3$",
    )
    ax.scatter(
        srednia_reszta_sasiadow[maska_male],
        przesuniecie_bym2_m3[maska_male],
        color="#eb6834",
        edgecolor="black",
        lw=0.6,
        alpha=0.9,
        s=55,
        label=r"Hrabstwa z małą liczbą domów ($n_j \leq 3$)",
    )
    ax.axhline(0, color="black", linestyle=":", lw=1)
    ax.axvline(0, color="black", linestyle=":", lw=1)
    ax.set_xlabel(r"Średnia reszta M3 u sąsiadów: $\frac{1}{d_j}\sum_{k\sim j}(a_{k,\mathrm{M3}} - \gamma_0 - \gamma_1 u_k)$")
    ax.set_ylabel(r"Korekta przestrzenna: $a_{j,\mathrm{BYM2}} - a_{j,\mathrm{M3}}$")
    ax.set_title(f"Ściąganie hrabstw w stronę sąsiadów w modelu BYM2 ({zestaw.opis.state_name})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "bym2_sciaganie_do_sasiadow.png", dpi=200)
    plt.close(fig)

    # =========================================================================
    # ZADANIE 6.3: Uran a efekt przestrzenny (zakłócenie przestrzenne)
    # =========================================================================
    print("\n" + "=" * 82)
    print("ZADANIE 6.3: URAN A EFEKT PRZESTRZENNY (ZAKŁÓCENIE PRZESTRZENNE)")
    print("=" * 82)

    m_bym2_bez_u = zbuduj_bym2(dane_mod, W, s_bym2, z_uranem=False)
    with m_bym2_bez_u:
        idata_bym2_bez_u = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.95, random_seed=2026, progressbar=False
        )

    sprawdz_diagnostyke("BYM2 (bez uranu)", idata_bym2_bez_u)
    idata_bym2_bez_u.to_netcdf(out_dir / "bym2_bez_uranu_idata.nc")

    g1_m3 = idata_m3.posterior["g1"].to_numpy().ravel()
    sigma_a_m3 = idata_m3.posterior["sigma_a"].to_numpy().ravel()

    g1_icar = idata_icar.posterior["g1"].to_numpy().ravel()
    sigma_b_icar = idata_icar.posterior["sigma_b"].to_numpy().ravel()

    g1_bym2 = idata_bym2.posterior["g1"].to_numpy().ravel()
    sigma_b_bym2_bez = idata_bym2_bez_u.posterior["sigma_b"].to_numpy().ravel()
    rho_bym2_bez = idata_bym2_bez_u.posterior["rho"].to_numpy().ravel()

    # Korelacja a posteriori efektu przestrzennego b_j z u_j w modelu BYM2 (+ uran)
    b_bym2_samples = idata_bym2.posterior["b"].to_numpy().reshape(-1, n_counties)
    u_cent = u - u.mean()
    u_norm = np.sqrt(np.sum(u_cent ** 2))
    b_cent = b_bym2_samples - b_bym2_samples.mean(axis=1, keepdims=True)
    b_norm = np.sqrt(np.sum(b_cent ** 2, axis=1))
    kor_b_u = (b_cent @ u_cent) / (b_norm * u_norm)

    print("\n  Porównanie parametrów (mediana [przedział 89%]):")
    print(f"    - M3 (tylko uran):       gamma_1 = {formatuj_przedzial(g1_m3, 3)}, sigma_a = {formatuj_przedzial(sigma_a_m3, 3)}")
    print(f"    - ICAR (+ uran):         gamma_1 = {formatuj_przedzial(g1_icar, 3)}, sigma_b = {formatuj_przedzial(sigma_b_icar, 3)}")
    print(f"    - BYM2 (+ uran):         gamma_1 = {formatuj_przedzial(g1_bym2, 3)}, sigma_b = {formatuj_przedzial(sigma_b_bym2, 3)}, rho = {formatuj_przedzial(rho_bym2, 3)}")
    print(f"    - BYM2 (bez uranu):      sigma_b = {formatuj_przedzial(sigma_b_bym2_bez, 3)}, rho = {formatuj_przedzial(rho_bym2_bez, 3)}")
    print(f"    - Korelacja r(b_j, u_j) w BYM2 (+ uran): {formatuj_przedzial(kor_b_u, 3)}")

    narysuj_graf_przyczynowy(out_dir)
    print(f"\nZapisano wszystkie wyniki, mapy i wykresy Etapu 6 w katalogu: {out_dir.resolve()}")


if __name__ == "__main__":
    sciezka = sys.argv[1] if len(sys.argv) > 1 else "przyklad"
    uruchom_etap6(sciezka)