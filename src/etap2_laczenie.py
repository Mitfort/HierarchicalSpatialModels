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

from dane import ZestawRadon, wczytaj_zestaw


def podsumuj_probki(probki: np.ndarray) -> tuple[float, float, float]:
    """Zwraca (mediana, dolna_granica_89%, gorna_granica_89%) z wektora próbek."""
    q055, med, q945 = np.quantile(probki, [0.055, 0.5, 0.945])
    return float(med), float(q055), float(q945)


def formatuj_przedzial(probki: np.ndarray, precyzja: int = 3) -> str:
    med, lo, hi = podsumuj_probki(probki)
    return f"{med:.{precyzja}f} [{lo:.{precyzja}f}; {hi:.{precyzja}f}]"


def zbuduj_m0(dane_mod: dict) -> pm.Model:
    """M0: pełne łączenie (complete pooling)."""
    coords = {"house": np.arange(len(dane_mod["y"]))}
    with pm.Model(coords=coords) as model:
        a = pm.Normal("a", 1.0, 1.0)
        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def zbuduj_m1(dane_mod: dict) -> pm.Model:
    """M1: brak łączenia (no pooling) z niezależnym a priori dla każdego hrabstwa."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        a = pm.Normal("a", 1.0, 1.5, dims="county")
        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def zbuduj_m2_niescentrowany(dane_mod: dict) -> pm.Model:
    """M2: częściowe łączenie (partial pooling), parametryzacja niescentrowana."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        mu_a = pm.Normal("mu_a", 1.0, 1.0)
        sigma_a = pm.HalfNormal("sigma_a", 0.5)
        z = pm.Normal("z", 0.0, 1.0, dims="county")
        a = pm.Deterministic("a", mu_a + sigma_a * z, dims="county")

        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def zbuduj_m2_scentrowany(dane_mod: dict) -> pm.Model:
    """M2: częściowe łączenie (partial pooling), parametryzacja scentrowana."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        mu_a = pm.Normal("mu_a", 1.0, 1.0)
        sigma_a = pm.HalfNormal("sigma_a", 0.5)
        a = pm.Normal("a", mu_a, sigma_a, dims="county")

        beta = pm.Normal("beta", 0.0, 1.0)
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def kontrola_predykcyjna_a_priori(
    zestaw: ZestawRadon, dane_mod: dict, out_dir: Path
) -> None:
    """Porównuje rozkłady predykcyjne a priori: słabo informacyjne vs N(0, 10^2)."""
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }

    # 1. Model ze słabo informacyjnymi rozkładami a priori
    m_slaby = zbuduj_m2_niescentrowany(dane_mod)

    # 2. Model z "nieinformacyjnymi" szerokimi rozkładami N(0, 10^2) i HalfNormal(10)
    with pm.Model(coords=coords) as m_szeroki:
        mu_a = pm.Normal("mu_a", 0.0, 10.0)
        sigma_a = pm.HalfNormal("sigma_a", 10.0)
        z = pm.Normal("z", 0.0, 1.0, dims="county")
        a = pm.Deterministic("a", mu_a + sigma_a * z, dims="county")

        beta = pm.Normal("beta", 0.0, 10.0)
        sigma_y = pm.HalfNormal("sigma_y", 10.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")

    prog = zestaw.opis.action_level
    wyniki_ppc: dict[str, dict[str, np.ndarray]] = {}

    print("\n" + "=" * 76)
    print("KONTROLA PREDYKCYJNA A PRIORI (1000 losowań)")
    print("=" * 76)

    for nazwa, model in [
        ("Słabo informacyjne", m_slaby),
        ("Nieinformacyjne N(0, 10^2)", m_szeroki),
    ]:
        with model:
            prior_idata = pm.sample_prior_predictive(draws=1000, random_seed=2026)

        a_pr = prior_idata.prior["a"].to_numpy().reshape(-1, len(dane_mod["counties"]))
        beta_pr = prior_idata.prior["beta"].to_numpy().reshape(-1)
        y_pr = prior_idata.prior_predictive["y"].to_numpy().reshape(-1, len(dane_mod["y"]))

        # Bezpieczne eksponencjowanie (dla N(0, 10^2) występują nadmiary float64)
        with np.errstate(over="ignore"):
            geom_hrabstwa = np.exp(a_pr)
            stosunek_max_min = np.exp(a_pr.max(axis=1) - a_pr.min(axis=1))
            stosunek_pieter = np.exp(beta_pr)
            odsetek_powyzej_4 = 100.0 * (np.exp(y_pr) >= prog).mean(axis=1)

        wyniki_ppc[nazwa] = {
            "geom_hrabstwa": geom_hrabstwa.ravel(),
            "odsetek_powyzej_4": odsetek_powyzej_4,
            "stosunek_max_min": stosunek_max_min,
            "stosunek_pieter": stosunek_pieter,
        }

        print(f"\nWariant: {nazwa}")
        print(
            f"  - Śr. geom. w hrabstwie [pCi/L]:    "
            f"{formatuj_przedzial(geom_hrabstwa.ravel(), 2)}"
        )
        print(
            f"  - Odsetek domów > {prog} pCi/L [%]:   "
            f"{formatuj_przedzial(odsetek_powyzej_4, 1)}"
        )
        print(
            f"  - Stosunek max/min śr. geom.:       "
            f"{formatuj_przedzial(stosunek_max_min, 2)}"
        )
        print(
            f"  - Stosunek parter/piwnica (e^beta): "
            f"{formatuj_przedzial(stosunek_pieter, 2)}"
        )

    # Wykres porównawczy rozkładów a priori w skali log10 (dla czytelności obu wariantów)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    metryki = [
        ("geom_hrabstwa", "Śr. geometryczna w hrabstwie [pCi/L]", True),
        ("odsetek_powyzej_4", f"Odsetek domów >= {prog} pCi/L [%]", False),
        ("stosunek_max_min", "Stosunek max / min śr. geom. w stanie", True),
        ("stosunek_pieter", "Stosunek parter / piwnica (exp(beta))", True),
    ]

    for ax, (klucz, tytul, skala_log) in zip(axes.ravel(), metryki):
        for nazwa, kolor in [
            ("Słabo informacyjne", "#2a78d6"),
            ("Nieinformacyjne N(0, 10^2)", "#eb6834"),
        ]:
            vals = wyniki_ppc[nazwa][klucz]
            vals = vals[np.isfinite(vals) & (vals > 0)] if skala_log else vals[np.isfinite(vals)]
            if skala_log:
                vals_plot = np.log10(np.clip(vals, 1e-12, 1e12))
                ax.hist(vals_plot, bins=40, density=True, alpha=0.5, label=nazwa, color=kolor)
                ax.set_xlabel(r"$\log_{10}(\mathrm{wartość})$")
            else:
                ax.hist(vals, bins=30, density=True, alpha=0.5, label=nazwa, color=kolor)
                ax.set_xlabel("Odsetek [%]")
        ax.set_title(tytul, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Kontrola predykcyjna a priori: słabo informacyjne vs N(0, 10^2)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "prior_predictive_check.png", dpi=200)
    plt.close(fig)


def porownaj_parametryzacje_m2(
    zestaw: ZestawRadon, dane_mod: dict, out_dir: Path, ziarna: list[int]
) -> tuple[az.InferenceData, az.InferenceData]:
    """Porównuje parametryzację scentrowaną i niescentrowaną M2 na wielu ziarnach."""
    print("\n" + "=" * 76)
    print("PORÓWNANIE PARAMETRYZACJI M2 (SCENTROWANA VS NIESCENTROWANA)")
    print("=" * 76)

    wiersze_diag = []
    ostatnie_cent: az.InferenceData | None = None
    ostatnie_noncent: az.InferenceData | None = None

    for nazwa_param, konstruktor in [
        ("scentrowana", zbuduj_m2_scentrowany),
        ("niescentrowana", zbuduj_m2_niescentrowany),
    ]:
        model = konstruktor(dane_mod)
        for seed in ziarna:
            t0 = time.perf_counter()
            with model:
                idata = pm.sample(
                    draws=1000,
                    tune=1000,
                    chains=4,
                    target_accept=0.90,
                    random_seed=seed,
                    progressbar=False,
                )
            czas_s = time.perf_counter() - t0

            n_div = int(idata.sample_stats["diverging"].sum().to_numpy())
            diag_df = az.summary(
                idata, var_names=["sigma_a", "a"], kind="diagnostics", round_to="none"
            )
            max_rhat = float(diag_df["r_hat"].max())
            ess_bulk_sigma = float(diag_df.loc["sigma_a", "ess_bulk"])
            ess_tail_sigma = float(diag_df.loc["sigma_a", "ess_tail"])

            a_diag = diag_df.loc[diag_df.index.str.startswith("a[")]
            min_ess_bulk_a = float(a_diag["ess_bulk"].min())
            min_ess_tail_a = float(a_diag["ess_tail"].min())

            wiersze_diag.append(
                {
                    "parametryzacja": nazwa_param,
                    "seed": seed,
                    "czas_s": round(czas_s, 2),
                    "rozbieznosci": n_div,
                    "max_r_hat": round(max_rhat, 4),
                    "ess_bulk_sigma_a": round(ess_bulk_sigma, 1),
                    "ess_tail_sigma_a": round(ess_tail_sigma, 1),
                    "min_ess_bulk_a": round(min_ess_bulk_a, 1),
                    "min_ess_tail_a": round(min_ess_tail_a, 1),
                    "ess_sigma_na_sek": round(ess_bulk_sigma / czas_s, 1),
                }
            )

            if nazwa_param == "scentrowana":
                ostatnie_cent = idata
            else:
                ostatnie_noncent = idata

    df_porownanie = pd.DataFrame(wiersze_diag)
    print(df_porownanie.to_string(index=False))
    df_porownanie.to_csv(out_dir / "diagnostyka_parametryzacji_m2.csv", index=False)

    # Wykres „lejka” (funnel): log(sigma_a) vs a_j (cent) oraz z_j (non-cent)
    # Wybieramy hrabstwo z 1 domem oraz hrabstwo z największą liczbą domów
    zliczenia = np.bincount(dane_mod["county"], minlength=len(dane_mod["counties"]))
    idx_1_dom = int(np.where(zliczenia == 1)[0][0])
    idx_max_domow = int(np.argmax(zliczenia))

    wybrane_hrabstwa = [
        (idx_1_dom, f"{zestaw.hrabstwa[idx_1_dom].name} (n={zliczenia[idx_1_dom]})"),
        (idx_max_domow, f"{zestaw.hrabstwa[idx_max_domow].name} (n={zliczenia[idx_max_domow]})"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    assert ostatnie_cent is not None and ostatnie_noncent is not None

    for col_idx, (c_idx, opis_hr) in enumerate(wybrane_hrabstwa):
        # Wiersz 0: scentrowana (log sigma_a vs a_j)
        ax_c = axes[0, col_idx]
        sig_c = np.log(ostatnie_cent.posterior["sigma_a"].to_numpy().ravel())
        a_c = ostatnie_cent.posterior["a"].isel(county=c_idx).to_numpy().ravel()
        div_c = ostatnie_cent.sample_stats["diverging"].to_numpy().ravel().astype(bool)

        ax_c.scatter(a_c[~div_c], sig_c[~div_c], s=8, alpha=0.35, color="#1f77b4", label="OK")
        if div_c.any():
            ax_c.scatter(
                a_c[div_c], sig_c[div_c], s=22, alpha=0.9, color="crimson", label="Rozbieżność"
            )
        ax_c.set_title(f"Scentrowana: {opis_hr}", fontsize=10)
        ax_c.set_xlabel(r"$a_j$")
        ax_c.set_ylabel(r"$\log \sigma_a$")
        ax_c.grid(alpha=0.25)
        ax_c.legend(fontsize=8)

        # Wiersz 1: niescentrowana (log sigma_a vs z_j)
        ax_nc = axes[1, col_idx]
        sig_nc = np.log(ostatnie_noncent.posterior["sigma_a"].to_numpy().ravel())
        z_nc = ostatnie_noncent.posterior["z"].isel(county=c_idx).to_numpy().ravel()
        div_nc = ostatnie_noncent.sample_stats["diverging"].to_numpy().ravel().astype(bool)

        ax_nc.scatter(z_nc[~div_nc], sig_nc[~div_nc], s=8, alpha=0.35, color="#2ca02c", label="OK")
        if div_nc.any():
            ax_nc.scatter(
                z_nc[div_nc], sig_nc[div_nc], s=22, alpha=0.9, color="crimson", label="Rozbieżność"
            )
        ax_nc.set_title(f"Niescentrowana: {opis_hr}", fontsize=10)
        ax_nc.set_xlabel(r"$z_j$")
        ax_nc.set_ylabel(r"$\log \sigma_a$")
        ax_nc.grid(alpha=0.25)
        ax_nc.legend(fontsize=8)

    fig.suptitle("Geometria rozkładu a posteriori (zjawisko lejka) w modelu M2", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "lejek_parametryzacja.png", dpi=200)
    plt.close(fig)

    return ostatnie_cent, ostatnie_noncent


def sprawdz_diagnostyke_ogolna(nazwa: str, idata: az.InferenceData) -> None:
    """Wypisuje krótkie podsumowanie diagnostyk NUTS dla danego modelu."""
    n_div = int(idata.sample_stats["diverging"].sum().to_numpy())
    summary = az.summary(idata, kind="diagnostics", round_to="none")
    max_rhat = float(summary["r_hat"].max())
    min_ess_bulk = float(summary["ess_bulk"].min())
    min_ess_tail = float(summary["ess_tail"].min())
    print(
        f"  [{nazwa:<4}] rozbieżności = {n_div}, max R-hat = {max_rhat:.4f}, "
        f"min ESS (bulk/tail) = {min_ess_bulk:.0f} / {min_ess_tail:.0f}"
    )


def uruchom_etap2(katalog_zestawu: str | Path, katalog_wyjsciowy: str | Path = "wyniki_etap2") -> None:
    zestaw = wczytaj_zestaw(katalog_zestawu)
    dane_mod = zestaw.przygotuj_dane_modelu()
    out_dir = Path(katalog_wyjsciowy)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Kontrola predykcyjna a priori
    kontrola_predykcyjna_a_priori(zestaw, dane_mod, out_dir)

    # 2. Porównanie parametryzacji M2 (scentrowana vs niescentrowana)
    _, idata_m2 = porownaj_parametryzacje_m2(
        zestaw, dane_mod, out_dir, ziarna=[2026, 2027, 2028]
    )

    # 3. Dopasowanie M0 i M1 (oraz obliczenie log-wiarygodności dla M0, M1, M2)
    print("\n" + "=" * 76)
    print("DOPASOWANIE MODELI M0, M1, M2 ORAZ DIAGNOSTYKA NUTS")
    print("=" * 76)

    m0 = zbuduj_m0(dane_mod)
    with m0:
        idata_m0 = pm.sample(draws=1000, tune=1000, chains=4, random_seed=2026, progressbar=False)
        pm.compute_log_likelihood(idata_m0)

    m1 = zbuduj_m1(dane_mod)
    with m1:
        idata_m1 = pm.sample(draws=1000, tune=1000, chains=4, random_seed=2026, progressbar=False)
        pm.compute_log_likelihood(idata_m1)

    m2_nc = zbuduj_m2_niescentrowany(dane_mod)
    with m2_nc:
        pm.compute_log_likelihood(idata_m2)

    sprawdz_diagnostyke_ogolna("M0", idata_m0)
    sprawdz_diagnostyke_ogolna("M1", idata_m1)
    sprawdz_diagnostyke_ogolna("M2", idata_m2)

    # Zapis dopasowanych modeli na dysk do wykorzystania w Etapie 3 i 4
    idata_m0.to_netcdf(out_dir / "m0_idata.nc")
    idata_m1.to_netcdf(out_dir / "m1_idata.nc")
    idata_m2.to_netcdf(out_dir / "m2_idata.nc")

    # 4. Podsumowanie parametrów M2 (liczone próbka po próbce!)
    sigma_a = idata_m2.posterior["sigma_a"].to_numpy().ravel()
    sigma_y = idata_m2.posterior["sigma_y"].to_numpy().ravel()
    beta = idata_m2.posterior["beta"].to_numpy().ravel()
    mu_a = idata_m2.posterior["mu_a"].to_numpy().ravel()

    icc = (sigma_a ** 2) / (sigma_a ** 2 + sigma_y ** 2)
    n_star = (sigma_y ** 2) / (sigma_a ** 2)
    exp_beta = np.exp(beta)

    print("\n" + "=" * 76)
    print("PARAMETRY A POSTERIORI MODELU M2 (mediana [przedział 89%])")
    print("=" * 76)
    print(f"  - mu_a:                  {formatuj_przedzial(mu_a, 3)}")
    print(f"  - sigma_a:               {formatuj_przedzial(sigma_a, 3)}")
    print(f"  - sigma_y:               {formatuj_przedzial(sigma_y, 3)}")
    print(f"  - ICC:                   {formatuj_przedzial(icc, 3)}")
    print(f"  - n* = sigma_y^2/sigma_a^2: {formatuj_przedzial(n_star, 2)}")
    print(f"  - beta:                  {formatuj_przedzial(beta, 3)}")
    print(f"  - exp(beta) (parter/piwnica): {formatuj_przedzial(exp_beta, 3)}")

    # 5. Wykres ściągania (shrinkage): mediany a_j z M1 vs M2 względem n_j
    zliczenia = np.bincount(dane_mod["county"], minlength=len(dane_mod["counties"]))
    maska_z_danymi = zliczenia > 0

    med_a_m1 = idata_m1.posterior["a"].median(("chain", "draw")).to_numpy()[maska_z_danymi]
    med_a_m2 = idata_m2.posterior["a"].median(("chain", "draw")).to_numpy()[maska_z_danymi]
    nj_z_danymi = zliczenia[maska_z_danymi]
    nazwy_z_danymi = [h.name for h, m in zip(zestaw.hrabstwa, maska_z_danymi) if m]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    # Linie łączące oszacowanie M1 (brak łączenia) z M2 (częściowe łączenie)
    for n_val, y_m1, y_m2 in zip(nj_z_danymi, med_a_m1, med_a_m2):
        ax.plot([n_val, n_val], [y_m1, y_m2], color="gray", alpha=0.45, linewidth=1.0, zorder=1)

    ax.scatter(
        nj_z_danymi, med_a_m1, color="#eb6834", alpha=0.85, s=42, label="M1 (brak łączenia)", zorder=2
    )
    ax.scatter(
        nj_z_danymi, med_a_m2, color="#2a78d6", alpha=0.90, s=42, label="M2 (częściowe łączenia)", zorder=3
    )

    med_mu_a = float(np.median(mu_a))
    ax.axhline(
        med_mu_a,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=rf"Średnia stanowa $\hat{{\mu}}_a = {med_mu_a:.2f}$",
    )

    # Podpisanie 2 najbardziej skrajnych hrabstw z n_j = 1
    idx_n1 = np.where(nj_z_danymi == 1)[0]
    if len(idx_n1) > 0:
        ekstrema_n1 = [idx_n1[np.argmin(med_a_m1[idx_n1])], idx_n1[np.argmax(med_a_m1[idx_n1])]]
        for idx in set(ekstrema_n1):
            ax.annotate(
                f"{nazwy_z_danymi[idx]} (n=1)",
                xy=(nj_z_danymi[idx], med_a_m1[idx]),
                xytext=(6, 0),
                textcoords="offset points",
                fontsize=8,
                color="#333333",
            )

    ax.set_xscale("log")
    ax.set_xlabel(r"Liczba zmierzonych domów w hrabstwie $n_j$ (skala logarytmiczna)")
    ax.set_ylabel(r"Mediana a posteriori $a_j$")
    ax.set_title(f"Efekt ściągania (shrinkage) w modelu M2 względem M1 ({zestaw.opis.state_name})")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "wykres_sciagania_m1_m2.png", dpi=200)
    plt.close(fig)

    print(f"\nZapisano wyniki, diagnostyki i wykresy w katalogu: {out_dir.resolve()}")


if __name__ == "__main__":
    sciezka = sys.argv[1] if len(sys.argv) > 1 else "przyklad"
    uruchom_etap2(sciezka)