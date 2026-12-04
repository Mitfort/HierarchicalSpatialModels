import os

# Ustawienia środowiskowe przed importem numpy/pymc
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from dane import ZestawRadon, wczytaj_zestaw


def podsumuj_probki(probki: np.ndarray) -> tuple[float, float, float]:
    """Zwraca (mediana, dolna_granica_89%, gorna_granica_89%) z wektora próbek."""
    q055, med, q945 = np.quantile(probki, [0.055, 0.5, 0.945])
    return float(med), float(q055), float(q945)


def formatuj_przedzial(probki: np.ndarray, precyzja: int = 3) -> str:
    med, lo, hi = podsumuj_probki(probki)
    return f"{med:.{precyzja}f} [{lo:.{precyzja}f}; {hi:.{precyzja}f}]"


def bezpieczne_summary(idata: az.InferenceData, **kwargs) -> pd.DataFrame:
    """Wywołuje az.summary z round_to='none' (z obsługą starszych wersji ArviZ)."""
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


def zbuduj_m3_niescentrowany(dane_mod: dict) -> pm.Model:
    """M3: model hierarchiczny z predyktorem uranu (parametryzacja niescentrowana)."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        g0 = pm.Normal("g0", 1.0, 1.0)
        g1 = pm.Normal("g1", 0.0, 1.0)
        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_a = pm.HalfNormal("sigma_a", 0.5)
        z = pm.Normal("z", 0.0, 1.0, dims="county")

        a = pm.Deterministic("a", g0 + g1 * dane_mod["u"] + sigma_a * z, dims="county")
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def zbuduj_m3_scentrowany(dane_mod: dict) -> pm.Model:
    """M3: wariant z parametryzacją scentrowaną (do porównania diagnostyk NUTS)."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        g0 = pm.Normal("g0", 1.0, 1.0)
        g1 = pm.Normal("g1", 0.0, 1.0)
        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_a = pm.HalfNormal("sigma_a", 0.5)

        a = pm.Normal("a", g0 + g1 * dane_mod["u"], sigma_a, dims="county")
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def zbuduj_m4(dane_mod: dict) -> pm.Model:
    """M4: M3 ze zmiennym efektem piętra beta_j skorelowanym z a_j (LKJ, niescentrowany)."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
        "effect": ["a", "beta"],
    }
    with pm.Model(coords=coords) as model:
        g0 = pm.Normal("g0", 1.0, 1.0)
        g1 = pm.Normal("g1", 0.0, 1.0)
        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        chol, corr, sds = pm.LKJCholeskyCov(
            "chol",
            n=2,
            eta=2.0,
            sd_dist=pm.HalfNormal.dist(0.5, shape=2),
            compute_corr=True,
        )
        z = pm.Normal("z", 0.0, 1.0, dims=("county", "effect"))
        dev = pt.dot(z, chol.T)

        a = pm.Deterministic("a", g0 + g1 * dane_mod["u"] + dev[:, 0], dims="county")
        b = pm.Deterministic("b", beta + dev[:, 1], dims="county")

        mu = a[dane_mod["county"]] + b[dane_mod["county"]] * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def sprawdz_diagnostyke(nazwa: str, idata: az.InferenceData) -> None:
    """Wypisuje diagnostyki NUTS (rozbieżności, max R-hat, min ESS)."""
    n_div = int(idata.sample_stats["diverging"].sum().to_numpy())
    diag = bezpieczne_summary(idata, kind="diagnostics")
    max_rhat = float(diag["r_hat"].max())
    min_ess_bulk = float(diag["ess_bulk"].min())
    min_ess_tail = float(diag["ess_tail"].min())
    print(
        f"  [{nazwa:<16}] rozbieżności = {n_div}, max R-hat = {max_rhat:.4f}, "
        f"min ESS (bulk/tail) = {min_ess_bulk:.0f} / {min_ess_tail:.0f}"
    )


def porownaj_parametryzacje_m3(dane_mod: dict) -> None:
    """Sprawdza zachowanie parametryzacji scentrowanej i niescentrowanej w M3 (mniejsze sigma_a)."""
    print("\n" + "=" * 78)
    print("DIAGNOSTYKA PARAMETRYZACJI M3 (SCENTROWANA VS NIESCENTROWANA)")
    print("=" * 78)

    for nazwa, konstruktor in [
        ("M3 scentrowany", zbuduj_m3_scentrowany),
        ("M3 niescentrowany", zbuduj_m3_niescentrowany),
    ]:
        model = konstruktor(dane_mod)
        t0 = time.perf_counter()
        with model:
            idata = pm.sample(
                draws=1000,
                tune=1000,
                chains=4,
                target_accept=0.90,
                random_seed=2026,
                progressbar=False,
            )
        czas_s = time.perf_counter() - t0
        n_div = int(idata.sample_stats["diverging"].sum().to_numpy())
        diag = bezpieczne_summary(idata, var_names=["sigma_a", "a"], kind="diagnostics")
        ess_sig = float(diag.loc["sigma_a", "ess_bulk"])
        print(
            f"  {nazwa:<18}: czas = {czas_s:5.2f} s, rozbieżności = {n_div:3d}, "
            f"max R-hat = {diag['r_hat'].max():.4f}, "
            f"ESS(sigma_a) = {ess_sig:6.1f} ({ess_sig / czas_s:5.1f}/s)"
        )


def uruchom_etap3(
    katalog_zestawu: str | Path,
    katalog_etap2: str | Path = "wyniki_etap2",
    katalog_wyjsciowy: str | Path = "wyniki_etap3",
) -> None:
    zestaw = wczytaj_zestaw(katalog_zestawu)
    dane_mod = zestaw.przygotuj_dane_modelu()
    in_dir = Path(katalog_etap2)
    out_dir = Path(katalog_wyjsciowy)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Porównanie parametryzacji scentrowanej i niescentrowanej dla M3
    porownaj_parametryzacje_m3(dane_mod)

    # 2. Dopasowanie M3 (niescentrowany) i M4 (zmienne nachylenia LKJ)
    print("\n" + "=" * 78)
    print("DOPASOWANIE MODELI M3 I M4 ORAZ DIAGNOSTYKA NUTS")
    print("=" * 78)

    m3 = zbuduj_m3_niescentrowany(dane_mod)
    with m3:
        idata_m3 = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            target_accept=0.90,
            random_seed=2026,
            progressbar=False,
        )
        pm.compute_log_likelihood(idata_m3)

    m4 = zbuduj_m4(dane_mod)
    with m4:
        idata_m4 = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            target_accept=0.95,
            random_seed=2026,
            progressbar=False,
        )
        pm.compute_log_likelihood(idata_m4)

    sprawdz_diagnostyke("M3", idata_m3)
    sprawdz_diagnostyke("M4", idata_m4)

    # Zapis dopasowanych modeli M3 i M4 do wykorzystania w Etapie 4
    idata_m3.to_netcdf(out_dir / "m3_idata.nc")
    idata_m4.to_netcdf(out_dir / "m4_idata.nc")

    # 3. Analiza parametrów M3 i części wariancji wyjaśnionej przez uran
    g0_m3 = idata_m3.posterior["g0"].to_numpy().ravel()
    g1_m3 = idata_m3.posterior["g1"].to_numpy().ravel()
    beta_m3 = idata_m3.posterior["beta"].to_numpy().ravel()
    sigma_a_m3 = idata_m3.posterior["sigma_a"].to_numpy().ravel()
    sigma_y_m3 = idata_m3.posterior["sigma_y"].to_numpy().ravel()

    mnoznik_2x_uran = 2.0 ** g1_m3

    # Wczytanie M2 z Etapu 2 do porównania wariancji między hrabstwami
    sciezka_m2 = in_dir / "m2_idata.nc"
    if not sciezka_m2.is_file():
        raise FileNotFoundError(
            f"Brak pliku '{sciezka_m2}'. Uruchom najpierw etap2_laczenie.py."
        )
    idata_m2 = az.from_netcdf(sciezka_m2)
    sigma_a_m2 = idata_m2.posterior["sigma_a"].to_numpy().ravel()

    # Odsetek wariancji między hrabstwami wyjaśniony przez uran: 1 - sigma_a(M3)^2 / sigma_a(M2)^2
    udzial_wyjasniony = 1.0 - (sigma_a_m3 ** 2) / (sigma_a_m2 ** 2)
    udzial_z_median = 1.0 - (np.median(sigma_a_m3) ** 2) / (np.median(sigma_a_m2) ** 2)

    print("\n" + "=" * 78)
    print("WYNIKI MODELU M3 (mediana [przedział 89%])")
    print("=" * 78)
    print(f"  - gamma_0:                         {formatuj_przedzial(g0_m3, 3)}")
    print(f"  - gamma_1:                         {formatuj_przedzial(g1_m3, 3)}")
    print(f"  - 2^(gamma_1) (mnożnik dla 2x U):  {formatuj_przedzial(mnoznik_2x_uran, 3)}")
    print(f"  - beta:                            {formatuj_przedzial(beta_m3, 3)}")
    print(f"  - sigma_y:                         {formatuj_przedzial(sigma_y_m3, 3)}")
    print(f"  - sigma_a (M3):                    {formatuj_przedzial(sigma_a_m3, 3)}")
    print(f"  - sigma_a (M2, dla porównania):    {formatuj_przedzial(sigma_a_m2, 3)}")
    print(
        f"  - Część wariancji wyjaśniona przez uran (próbka po próbce): "
        f"{formatuj_przedzial(100.0 * udzial_wyjasniony, 1)}%"
    )
    print(
        f"  - Część wariancji wyjaśniona przez uran (z median sigma_a): "
        f"{100.0 * udzial_z_median:.1f}%"
    )

    # 4. Wykres a_j względem u_j z prostą regresji i wyróżnieniem hrabstw bez danych uczących
    u = dane_mod["u"]
    zliczenia = np.bincount(dane_mod["county"], minlength=len(dane_mod["counties"]))
    ma_dane = zliczenia > 0

    a_probki = idata_m3.posterior["a"].to_numpy().reshape(-1, len(u))
    a_med = np.median(a_probki, axis=0)
    a_lo = np.quantile(a_probki, 0.055, axis=0)
    a_hi = np.quantile(a_probki, 0.945, axis=0)

    u_siatka = np.linspace(u.min() - 0.1, u.max() + 0.1, 200)
    linia_probki = g0_m3[:, None] + g1_m3[:, None] * u_siatka[None, :]
    linia_med = np.median(linia_probki, axis=0)
    linia_lo = np.quantile(linia_probki, 0.055, axis=0)
    linia_hi = np.quantile(linia_probki, 0.945, axis=0)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(
        u_siatka,
        linia_med,
        color="black",
        linewidth=1.5,
        label=r"Regresja $\gamma_0 + \gamma_1 u$ (mediana i 89%)",
        zorder=2,
    )
    ax.fill_between(u_siatka, linia_lo, linia_hi, color="gray", alpha=0.2, zorder=1)

    ax.errorbar(
        u[ma_dane],
        a_med[ma_dane],
        yerr=[a_med[ma_dane] - a_lo[ma_dane], a_hi[ma_dane] - a_med[ma_dane]],
        fmt="o",
        color="#2a78d6",
        ecolor="#2a78d6",
        elinewidth=1.0,
        alpha=0.75,
        markersize=5,
        label=f"Hrabstwa z danymi uczącymi (n={ma_dane.sum()})",
        zorder=3,
    )

    if (~ma_dane).any():
        ax.errorbar(
            u[~ma_dane],
            a_med[~ma_dane],
            yerr=[a_med[~ma_dane] - a_lo[~ma_dane], a_hi[~ma_dane] - a_med[~ma_dane]],
            fmt="D",
            color="#eb6834",
            ecolor="#eb6834",
            elinewidth=1.2,
            alpha=0.95,
            markersize=6,
            label=f"Hrabstwa bez danych uczących (n={(~ma_dane).sum()})",
            zorder=4,
        )

    ax.set_xlabel(r"Logarytm stężenia uranu w glebie $u_j = \ln(\mathrm{uran}_j)$")
    ax.set_ylabel(r"Oszacowany poziom hrabstwa $a_j$ (mediana i 89%)")
    ax.set_title(f"Model M3: efekt hrabstwa względem uranu ({zestaw.opis.state_name})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "m3_aj_vs_uran.png", dpi=200)
    plt.close(fig)

    # 5. Analiza parametrów M4 (zmienne nachylenia LKJ)
    g0_m4 = idata_m4.posterior["g0"].to_numpy().ravel()
    g1_m4 = idata_m4.posterior["g1"].to_numpy().ravel()
    beta_m4 = idata_m4.posterior["beta"].to_numpy().ravel()
    sigma_y_m4 = idata_m4.posterior["sigma_y"].to_numpy().ravel()

    chol_stds = idata_m4.posterior["chol_stds"].to_numpy()
    chol_corr = idata_m4.posterior["chol_corr"].to_numpy()

    sigma_a_m4 = chol_stds[..., 0].ravel()
    sigma_beta_m4 = chol_stds[..., 1].ravel()
    r_abeta_m4 = chol_corr[..., 0, 1].ravel()

    print("\n" + "=" * 78)
    print("WYNIKI MODELU M4 (ZMIENNE NACHYLENIA LKJ, mediana [przedział 89%])")
    print("=" * 78)
    print(f"  - gamma_0:                         {formatuj_przedzial(g0_m4, 3)}")
    print(f"  - gamma_1:                         {formatuj_przedzial(g1_m4, 3)}")
    print(f"  - beta (średni efekt piętra):      {formatuj_przedzial(beta_m4, 3)}")
    print(f"  - sigma_a:                         {formatuj_przedzial(sigma_a_m4, 3)}")
    print(f"  - sigma_beta:                      {formatuj_przedzial(sigma_beta_m4, 3)}")
    print(f"  - r_(a, beta) (korelacja LKJ):     {formatuj_przedzial(r_abeta_m4, 3)}")
    print(f"  - sigma_y:                         {formatuj_przedzial(sigma_y_m4, 3)}")

    # 6. Porównanie wszystkich modeli M0-M4 przez PSIS-LOO po domach
    idata_m0 = az.from_netcdf(in_dir / "m0_idata.nc")
    idata_m1 = az.from_netcdf(in_dir / "m1_idata.nc")

    modele_loo = {
        "M0 (pełne łączenie)": idata_m0,
        "M1 (brak łączenia)": idata_m1,
        "M2 (częściowe łączenie)": idata_m2,
        "M3 (+ uran)": idata_m3,
        "M4 (+ zmienne nachylenia)": idata_m4,
    }

    df_loo = bezpieczne_compare(modele_loo)

    print("\n" + "=" * 78)
    print("PORÓWNANIE MODELI M0–M4 PRZEZ PSIS-LOO PO DOMACH")
    print("=" * 78)
    print(df_loo.to_string())
    df_loo.to_csv(out_dir / "porownanie_loo_m0_m4.csv")

    fig, ax_loo = plt.subplots(figsize=(9, 4.2))
    kol_elpd = "elpd" if "elpd" in df_loo.columns else "elpd_loo"
    elpd = df_loo[kol_elpd].to_numpy()
    se = df_loo["se"].to_numpy()
    se = df_loo["se"].to_numpy()
    etykiety = df_loo.index.tolist()
    y_pos = np.arange(len(etykiety))

    ax_loo.errorbar(elpd, y_pos, xerr=se, fmt="o", color="#2a78d6", ecolor="#2a78d6", capsize=4)
    ax_loo.axvline(elpd[0], color="gray", linestyle="--", linewidth=1.0)
    ax_loo.set_yticks(y_pos)
    ax_loo.set_yticklabels(etykiety)
    ax_loo.invert_yaxis()
    ax_loo.set_xlabel("elpd_loo (wyżej = lepsza predykcja)")
    ax_loo.set_title(f"Porównanie PSIS-LOO modeli M0–M4 ({zestaw.opis.state_name})")
    ax_loo.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "porownanie_loo_m0_m4.png", dpi=200)
    plt.close(fig)

    print(f"\nZapisano wyniki, tabele i wykresy w katalogu: {out_dir.resolve()}")


if __name__ == "__main__":
    sciezka = sys.argv[1] if len(sys.argv) > 1 else "przyklad"
    uruchom_etap3(sciezka)