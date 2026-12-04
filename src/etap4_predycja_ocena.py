import os

# Ustawienia środowiskowe przed importem numpy/scipy/arviz
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

from dane import ZestawRadon, wczytaj_zestaw


def podsumuj_probki_2d(probki: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dla tablicy (S, K) zwraca (mediana, kwantyl_5.5%, kwantyl_94.5%) wzdłuż osi próbek S."""
    q055, med, q945 = np.quantile(probki, [0.055, 0.5, 0.945], axis=0)
    return med, q055, q945


def wyciagnij_parametry_predykcyjne(
    nazwa_modelu: str, idata: az.InferenceData, liczba_hrabstw: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Zwraca spłaszczone próbki a posteriori (S = chains * draws):
      - a_samples: (S, liczba_hrabstw)
      - b_samples: (S, liczba_hrabstw)
      - sigma_y:   (S,)
    """
    post = idata.posterior
    sigma_y = post["sigma_y"].to_numpy().reshape(-1)
    n_samples = len(sigma_y)

    if nazwa_modelu == "M0":
        a_1d = post["a"].to_numpy().reshape(-1)
        beta_1d = post["beta"].to_numpy().reshape(-1)
        a_samples = np.repeat(a_1d[:, None], liczba_hrabstw, axis=1)
        b_samples = np.repeat(beta_1d[:, None], liczba_hrabstw, axis=1)
    elif nazwa_modelu in {"M1", "M2", "M3"}:
        a_samples = post["a"].to_numpy().reshape(n_samples, liczba_hrabstw)
        beta_1d = post["beta"].to_numpy().reshape(-1)
        b_samples = np.repeat(beta_1d[:, None], liczba_hrabstw, axis=1)
    elif nazwa_modelu == "M4":
        a_samples = post["a"].to_numpy().reshape(n_samples, liczba_hrabstw)
        b_samples = post["b"].to_numpy().reshape(n_samples, liczba_hrabstw)
    else:
        raise ValueError(f"Nieznany model: {nazwa_modelu}")

    return a_samples, b_samples, sigma_y


def kontrola_predykcyjna_a_posteriori(
    zestaw: ZestawRadon,
    dane_mod: dict,
    nazwa_modelu: str,
    idata: az.InferenceData,
    out_dir: Path,
) -> None:
    """
    Przeprowadza kontrolę predykcyjną a posteriori (PPC) dla wybranego modelu:
      1. Porównanie rozkładu y (dane uczące vs replikacje z modelu).
      2. Statystyka testowa: odsetek domów z R >= 4 pCi/L osobno dla piwnicy i parteru.
    """
    y_obs = dane_mod["y"]
    county_idx = dane_mod["county"]
    floor_idx = dane_mod["floor"]
    n_counties = len(dane_mod["counties"])
    n_houses = len(y_obs)

    a_samples, b_samples, sigma_y = wyciagnij_parametry_predykcyjne(
        nazwa_modelu, idata, n_counties
    )
    n_samples = len(sigma_y)

    # Losowanie replikacji y_rep dla każdej próbki a posteriori
    rng = np.random.default_rng(2026)
    mu_train = a_samples[:, county_idx] + b_samples[:, county_idx] * floor_idx[None, :]
    y_rep = rng.normal(loc=mu_train, scale=sigma_y[:, None])

    prog_y = np.log(zestaw.opis.action_level)
    poziom_ref = zestaw.opis.floor_levels[0]  # piwnica (floor == 0)
    poziom_alt = zestaw.opis.floor_levels[1]  # parter (floor == 1)

    maska_piwnica = floor_idx == 0
    maska_parter = floor_idx == 1

    obs_odsetek_piw = 100.0 * np.mean(y_obs[maska_piwnica] >= prog_y)
    obs_odsetek_par = 100.0 * np.mean(y_obs[maska_parter] >= prog_y)

    rep_odsetek_piw = 100.0 * np.mean(y_rep[:, maska_piwnica] >= prog_y, axis=1)
    rep_odsetek_par = 100.0 * np.mean(y_rep[:, maska_parter] >= prog_y, axis=1)

    med_piw, lo_piw, hi_piw = np.quantile(rep_odsetek_piw, [0.5, 0.055, 0.945])
    med_par, lo_par, hi_par = np.quantile(rep_odsetek_par, [0.5, 0.055, 0.945])
    pval_piw = float(np.mean(rep_odsetek_piw >= obs_odsetek_piw))
    pval_par = float(np.mean(rep_odsetek_par >= obs_odsetek_par))

    print("\n" + "=" * 80)
    print(f"KONTROLA PREDYKCYJNA A POSTERIORI — WYBRANY MODEL: {nazwa_modelu}")
    print("=" * 80)
    print(
        f"  - Odsetek domów >= {zestaw.opis.action_level} {zestaw.opis.unit} ({poziom_ref}): "
        f"obserwowany = {obs_odsetek_piw:.2f}%, "
        f"predykcja = {med_piw:.2f}% [{lo_piw:.2f}%; {hi_piw:.2f}%], "
        f"p-value = {pval_piw:.3f}"
    )
    print(
        f"  - Odsetek domów >= {zestaw.opis.action_level} {zestaw.opis.unit} ({poziom_alt}):  "
        f"obserwowany = {obs_odsetek_par:.2f}%, "
        f"predykcja = {med_par:.2f}% [{lo_par:.2f}%; {hi_par:.2f}%], "
        f"p-value = {pval_par:.3f}"
    )

    # Wykres PPC: (1) rozkład y, (2) odsetek > 4 pCi/L w piwnicy, (3) odsetek > 4 pCi/L na parterze
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    # Panel 1: Histogram y_obs vs pasmo 89% z replikacji y_rep
    bins = np.linspace(min(y_obs.min(), -2.5), max(y_obs.max(), 4.5), 28)
    axes[0].hist(
        y_obs,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#2a78d6",
        edgecolor="black",
        linewidth=0.5,
        label="Dane uczące (y)",
    )
    gestosci_rep = np.array(
        [np.histogram(y_rep[s], bins=bins, density=True)[0] for s in range(min(400, n_samples))]
    )
    srodki_bins = 0.5 * (bins[:-1] + bins[1:])
    axes[0].plot(
        srodki_bins,
        np.median(gestosci_rep, axis=0),
        color="#eb6834",
        linewidth=1.8,
        label="Mediana PPC",
    )
    axes[0].fill_between(
        srodki_bins,
        np.quantile(gestosci_rep, 0.055, axis=0),
        np.quantile(gestosci_rep, 0.945, axis=0),
        color="#eb6834",
        alpha=0.25,
        label="Przedział 89% PPC",
    )
    axes[0].set_xlabel(r"$y = \ln \max(R, 0.1)$")
    axes[0].set_ylabel("Gęstość")
    axes[0].set_title(f"Rozkład y ({nazwa_modelu})")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # Panel 2 i 3: Statystyka testowa odsetka domów >= 4 pCi/L
    for ax, rep_vals, obs_val, tytul_p in [
        (axes[1], rep_odsetek_piw, obs_odsetek_piw, f"Odsetek >= 4 pCi/L ({poziom_ref})"),
        (axes[2], rep_odsetek_par, obs_odsetek_par, f"Odsetek >= 4 pCi/L ({poziom_alt})"),
    ]:
        ax.hist(
            rep_vals,
            bins=25,
            density=True,
            alpha=0.65,
            color="#6baed6",
            edgecolor="black",
            linewidth=0.5,
            label="Rozkład PPC",
        )
        ax.axvline(
            obs_val,
            color="crimson",
            linestyle="--",
            linewidth=2.0,
            label=f"Obserwowany: {obs_val:.1f}%",
        )
        ax.set_xlabel("Odsetek domów [%]")
        ax.set_ylabel("Gęstość")
        ax.set_title(tytul_p)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle(f"Kontrola predykcyjna a posteriori — {nazwa_modelu} ({zestaw.opis.state_name})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / f"ppc_{nazwa_modelu.lower()}.png", dpi=200)
    plt.close(fig)


def oszacuj_ryzyko_hrabstw(
    zestaw: ZestawRadon,
    dane_mod: dict,
    nazwa_modelu: str,
    idata: az.InferenceData,
    out_dir: Path,
) -> pd.DataFrame:
    """
    Oblicza dla każdego hrabstwa (próbka po próbce!):
      - średnią geometryczną stężenia w piwnicy: exp(a_j) [mediana i 89% przedział],
      - prawdopodobieństwo przekroczenia 4 pCi/L przez nowy dom (piwnica i parter).
    Zapisuje pełną tabelę do CSV i wyświetla tabele dla top 5 ryzykownych oraz nowych hrabstw.
    """
    n_counties = len(dane_mod["counties"])
    a_samples, b_samples, sigma_y = wyciagnij_parametry_predykcyjne(
        nazwa_modelu, idata, n_counties
    )
    prog_y = np.log(zestaw.opis.action_level)

    # Wielkości liczone dla każdej próbki a posteriori osobno:
    geom_piwnica_samples = np.exp(a_samples)
    p_przekr_piwnica_samples = 1.0 - norm.cdf((prog_y - a_samples) / sigma_y[:, None])
    p_przekr_parter_samples = 1.0 - norm.cdf(
        (prog_y - (a_samples + b_samples)) / sigma_y[:, None]
    )

    geom_med, geom_lo, geom_hi = podsumuj_probki_2d(geom_piwnica_samples)
    p_piw_mean = np.mean(p_przekr_piwnica_samples, axis=0)
    p_par_mean = np.mean(p_przekr_parter_samples, axis=0)

    zliczenia_train = np.bincount(dane_mod["county"], minlength=n_counties)

    df_ryzyko = pd.DataFrame(
        {
            "county": [h.code for h in zestaw.hrabstwa],
            "name": [h.name for h in zestaw.hrabstwa],
            "n_train": zliczenia_train,
            "uranium_ppm": [h.uranium for h in zestaw.hrabstwa],
            "geom_piwnica_med": geom_med,
            "geom_piwnica_lo89": geom_lo,
            "geom_piwnica_hi89": geom_hi,
            "p_powyzej_4_piwnica": p_piw_mean,
            "p_powyzej_4_parter": p_par_mean,
        }
    )
    df_ryzyko["geom_piwnica_fmt"] = [
        f"{m:.2f} [{lo:.2f}; {hi:.2f}]"
        for m, lo, hi in zip(geom_med, geom_lo, geom_hi)
    ]

    df_ryzyko.to_csv(out_dir / f"ryzyko_hrabstwa_{nazwa_modelu.lower()}.csv", index=False)

    kolumny_wyswietlane = [
        "county",
        "name",
        "n_train",
        "uranium_ppm",
        "geom_piwnica_fmt",
        "p_powyzej_4_piwnica",
        "p_powyzej_4_parter",
    ]

    print("\n" + "=" * 80)
    print(f"5 HRABSTW O NAJWIĘKSZYM RYZYKU PRZEKROCZENIA 4 pCi/L ({nazwa_modelu})")
    print("=" * 80)
    top5 = df_ryzyko.sort_values("p_powyzej_4_piwnica", ascending=False).head(5)
    print(top5[kolumny_wyswietlane].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 80)
    print(f"HRABSTWA BEZ DANYCH UCZĄCYCH (n_train = 0) — PREDYKCJE ({nazwa_modelu})")
    print("=" * 80)
    bez_danych = df_ryzyko[df_ryzyko["n_train"] == 0].sort_values(
        "p_powyzej_4_piwnica", ascending=False
    )
    print(bez_danych[kolumny_wyswietlane].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    return df_ryzyko


def ocen_na_zbiorze_testowym(
    zestaw: ZestawRadon,
    dane_mod: dict,
    modele_idata: dict[str, az.InferenceData],
    out_dir: Path,
) -> pd.DataFrame:
    """
    Końcowa ocena na test.csv (osobno dla znanych i nowych hrabstw):
      - średnia log-gęstość predykcyjna: mean_i log(1/S * sum_s N(y_i | mu_i^(s), sigma_y^(s)))
      - RMSE predykcji y względem średniej predykcyjnej a posteriori E[y_i | dane]
      - porównanie z predykcją naiwną.
    """
    df_train = zestaw.jako_dataframe_uczace()
    df_test = zestaw.jako_dataframe_testowe()

    znane_hrabstwa = set(df_train["county"].unique())
    maska_znane = df_test["county"].isin(znane_hrabstwa).to_numpy()
    maska_nowe = ~maska_znane

    test_county_idx = np.array(
        [zestaw.indeks_hrabstwa[c] for c in df_test["county"]], dtype=np.int64
    )
    test_floor_idx = df_test["floor_code"].to_numpy(dtype=np.int64)
    y_test = df_test["y"].to_numpy(dtype=np.float64)
    n_counties = len(dane_mod["counties"])

    wyniki = []

    # 1. Ocena modeli bayesowskich M0–M4
    for nazwa, idata in modele_idata.items():
        a_samples, b_samples, sigma_y = wyciagnij_parametry_predykcyjne(
            nazwa, idata, n_counties
        )
        n_samples = len(sigma_y)

        # mu_test ma wymiar (S, N_test)
        mu_test = (
            a_samples[:, test_county_idx]
            + b_samples[:, test_county_idx] * test_floor_idx[None, :]
        )
        # Log-gęstość dla każdej próbki i domu testowego
        log_pdf = norm.logpdf(y_test[None, :], loc=mu_test, scale=sigma_y[:, None])
        lpd_per_house = logsumexp(log_pdf, axis=0) - np.log(n_samples)

        # Punktowa predykcja y_hat = E[y_i | dane] = mean_s(mu_i^(s))
        y_pred_point = np.mean(mu_test, axis=0)
        sq_err = (y_test - y_pred_point) ** 2

        wyniki.append(
            {
                "model": nazwa,
                "lpd_znane": float(np.mean(lpd_per_house[maska_znane])),
                "lpd_nowe": float(np.mean(lpd_per_house[maska_nowe])),
                "lpd_razem": float(np.mean(lpd_per_house)),
                "rmse_znane": float(np.sqrt(np.mean(sq_err[maska_znane]))),
                "rmse_nowe": float(np.sqrt(np.mean(sq_err[maska_nowe]))),
                "rmse_razem": float(np.sqrt(np.mean(sq_err))),
            }
        )

    # 2. Predykcja naiwna: średnia y w (hrabstwo, piętro) z danych uczących, a gdy brak -> średnia stanu
    srednia_stanu = float(df_train["y"].mean())
    sigma_naiwna = float(df_train["y"].std(ddof=1))
    mapa_hrabstwo_pietro = (
        df_train.groupby(["county", "floor"])["y"].mean().to_dict()
    )

    y_pred_naiwna = np.array(
        [
            mapa_hrabstwo_pietro.get((row["county"], row["floor"]), srednia_stanu)
            for _, row in df_test.iterrows()
        ],
        dtype=np.float64,
    )
    sq_err_naiwna = (y_test - y_pred_naiwna) ** 2
    lpd_naiwna = norm.logpdf(y_test, loc=y_pred_naiwna, scale=sigma_naiwna)

    wyniki.append(
        {
            "model": "Naiwna (śr. grupy / stanu)",
            "lpd_znane": float(np.mean(lpd_naiwna[maska_znane])),
            "lpd_nowe": float(np.mean(lpd_naiwna[maska_nowe])),
            "lpd_razem": float(np.mean(lpd_naiwna)),
            "rmse_znane": float(np.sqrt(np.mean(sq_err_naiwna[maska_znane]))),
            "rmse_nowe": float(np.sqrt(np.mean(sq_err_naiwna[maska_nowe]))),
            "rmse_razem": float(np.sqrt(np.mean(sq_err_naiwna))),
        }
    )

    df_wyniki = pd.DataFrame(wyniki)
    print("\n" + "=" * 80)
    print("KOŃCOWA OCENA NA ZBIORZE TESTOWYM (test.csv)")
    print(
        f"Liczba domów testowych: znane hrabstwa = {maska_znane.sum()}, "
        f"nowe hrabstwa = {maska_nowe.sum()}"
    )
    print("=" * 80)
    print(df_wyniki.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    df_wyniki.to_csv(out_dir / "ocena_test_csv.csv", index=False)
    return df_wyniki


def uruchom_etap4(
    katalog_zestawu: str | Path,
    wybrany_model: str = "M3",
    katalog_etap2: str | Path = "wyniki_etap2",
    katalog_etap3: str | Path = "wyniki_etap3",
    katalog_wyjsciowy: str | Path = "wyniki_etap4",
) -> None:
    zestaw = wczytaj_zestaw(katalog_zestawu)
    dane_mod = zestaw.przygotuj_dane_modelu()
    dir2 = Path(katalog_etap2)
    dir3 = Path(katalog_etap3)
    out_dir = Path(katalog_wyjsciowy)
    out_dir.mkdir(parents=True, exist_ok=True)

    sciezki_modeli = {
        "M0": dir2 / "m0_idata.nc",
        "M1": dir2 / "m1_idata.nc",
        "M2": dir2 / "m2_idata.nc",
        "M3": dir3 / "m3_idata.nc",
        "M4": dir3 / "m4_idata.nc",
    }

    modele_idata: dict[str, az.InferenceData] = {}
    for nazwa, sciezka in sciezki_modeli.items():
        if not sciezka.is_file():
            raise FileNotFoundError(
                f"Brak pliku '{sciezka}'. Upewnij się, że uruchomiłeś wcześniej Etap 2 i Etap 3."
            )
        modele_idata[nazwa] = az.from_netcdf(sciezka)

    wybrany_model = wybrany_model.upper()
    if wybrany_model not in modele_idata:
        raise ValueError(f"Niepoprawny wybrany_model: '{wybrany_model}'. Dostępne: {list(modele_idata)}")

    # 1. Kontrola predykcyjna a posteriori dla wybranego modelu
    kontrola_predykcyjna_a_posteriori(
        zestaw, dane_mod, wybrany_model, modele_idata[wybrany_model], out_dir
    )

    # 2. Ryzyko dla każdego hrabstwa (top 5 oraz hrabstwa bez danych uczących)
    oszacuj_ryzyko_hrabstw(
        zestaw, dane_mod, wybrany_model, modele_idata[wybrany_model], out_dir
    )

    # 3. Końcowa ocena wszystkich modeli M0–M4 oraz predykcji naiwnej na test.csv
    ocen_na_zbiorze_testowym(zestaw, dane_mod, modele_idata, out_dir)

    print(f"\nZapisano wyniki, tabele i wykres PPC w katalogu: {out_dir.resolve()}")


if __name__ == "__main__":
    sciezka = sys.argv[1] if len(sys.argv) > 1 else "przyklad"
    model_wybrany = sys.argv[2] if len(sys.argv) > 2 else "M3"
    uruchom_etap4(sciezka, wybrany_model=model_wybrany)