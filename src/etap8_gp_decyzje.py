import os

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
from scipy.ndimage import gaussian_filter1d
from scipy.special import erf, logsumexp
from scipy.stats import norm

from dane import ZestawRadon, wczytaj_zestaw
from etap3_uran_nachylenia import (
    bezpieczne_compare,
    bezpieczne_summary,
    formatuj_przedzial,
    zbuduj_m3_niescentrowany,
)
from etap6_przestrzenny import (
    loo_po_hrabstwach,
    oblicz_wspolczynnik_skalujacy_bym2,
    sprawdz_diagnostyke,
    zbuduj_bym2,
    zbuduj_macierz_sasiedztwa,
)

try:
    from mapy import draw_map, load_boundaries
except ImportError as exc:
    raise ImportError(
        "Nie znaleziono pliku 'mapy.py'. Skopiuj dołączony do projektu plik 'mapy.py' "
        "do bieżącego katalogu roboczego."
    ) from exc


def oblicz_wspolrzedne_km(zestaw: ZestawRadon) -> np.ndarray:
    """
    Rzutuje współrzędne (lon, lat) środków hrabstw na płaszczyznę (x, y) w km:
      x = R * delta_lon * cos(lat_0),  y = R * delta_lat,  R = 6371 km.
    """
    lon = np.array([h.lon for h in zestaw.hrabstwa], dtype=np.float64)
    lat = np.array([h.lat for h in zestaw.hrabstwa], dtype=np.float64)

    lat0 = float(np.mean(np.deg2rad(lat)))
    lon_mean = float(np.mean(np.deg2rad(lon)))
    lat_mean = float(np.mean(np.deg2rad(lat)))

    R_ziemi = 6371.0
    x = R_ziemi * (np.deg2rad(lon) - lon_mean) * np.cos(lat0)
    y = R_ziemi * (np.deg2rad(lat) - lat_mean)
    return np.column_stack([x, y])


def rozklad_odleglosci_sasiadow_km(zestaw: ZestawRadon, xy_km: np.ndarray) -> dict[str, float]:
    """Oblicza statystyki odległości [km] między środkami sąsiednich hrabstw."""
    dists = []
    for c1, c2 in zestaw.sasiedztwo:
        i = zestaw.indeks_hrabstwa[c1]
        j = zestaw.indeks_hrabstwa[c2]
        d = float(np.linalg.norm(xy_km[i] - xy_km[j]))
        dists.append(d)
    arr = np.array(dists, dtype=np.float64)
    q10, med, q90 = np.quantile(arr, [0.10, 0.50, 0.90])
    return {
        "n_par": float(len(arr)),
        "min": float(arr.min()),
        "q10": float(q10),
        "mediana": float(med),
        "srednia": float(arr.mean()),
        "q90": float(q90),
        "max": float(arr.max()),
    }


def zbuduj_m6_gp(dane_mod: dict, xy_km: np.ndarray, ell_params: dict) -> pm.Model:
    """
    M6: a_j = g0 + g1 * u_j + f(s_j) + sigma_e * e_j,
    gdzie f to proces gaussowski z jądrem Matérna 3/2 na współrzędnych w km,
    a e_j ~ N(0, 1) to niezależny efekt hrabstwa.
    """
    coords = {
        "county": dane_mod["counties"],
        "house": np.arange(len(dane_mod["y"])),
    }
    with pm.Model(coords=coords) as model:
        g0 = pm.Normal("g0", 1.0, 1.0)
        g1 = pm.Normal("g1", 0.0, 1.0)
        beta = pm.Normal("beta", 0.0, 1.0)

        ell = pm.InverseGamma("ell", **ell_params)
        eta = pm.HalfNormal("eta", 0.5)
        cov_func = (eta ** 2) * pm.gp.cov.Matern32(2, ls=ell)
        gp = pm.gp.Latent(cov_func=cov_func)
        f = gp.prior("f", X=xy_km, dims="county")

        sigma_e = pm.HalfNormal("sigma_e", 0.3)
        e = pm.Normal("e", 0.0, 1.0, dims="county")

        a = pm.Deterministic(
            "a", g0 + g1 * dane_mod["u"] + f + sigma_e * e, dims="county"
        )
        sigma_y = pm.HalfNormal("sigma_y", 1.0)

        mu = a[dane_mod["county"]] + beta * dane_mod["floor"]
        pm.Normal("y", mu, sigma_y, observed=dane_mod["y"], dims="house")
    return model


def probkuj_m6_z_ochrona(
    dane_mod: dict,
    xy_km: np.ndarray,
    ell_params: dict,
    draws: int = 1000,
    tune: int = 1000,
    seed: int = 2026,
) -> az.InferenceData:
    """Dopasowuje M6 z target_accept=0.99 i ponawia z 0.995 przy wystąpieniu rozbieżności."""
    model = zbuduj_m6_gp(dane_mod, xy_km, ell_params)
    for accept in (0.99, 0.995):
        with model:
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=4,
                target_accept=accept,
                random_seed=seed,
                progressbar=False,
            )
        n_div = int(idata.sample_stats["diverging"].sum().to_numpy())
        if n_div == 0:
            break
    with model:
        pm.compute_log_likelihood(idata)
    return idata


def _podzbior_danych_modelu(dane_mod: dict, maska_domow: np.ndarray) -> dict:
    """Zwraca kopię słownika danych uczących ograniczoną do wybranych domów."""
    return {
        "counties": dane_mod["counties"],
        "county": dane_mod["county"][maska_domow],
        "floor": dane_mod["floor"][maska_domow],
        "radon": dane_mod["radon"][maska_domow],
        "y": dane_mod["y"][maska_domow],
        "u": dane_mod["u"],
    }


def walidacja_krzyzowa_5krotna_hrabstwa(
    zestaw: ZestawRadon,
    dane_mod: dict,
    W: np.ndarray,
    s_bym2: float,
    xy_km: np.ndarray,
    ell_params: dict,
    n_splits: int = 5,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    Wykonuje K-krotną walidację krzyżową z podziałem po hrabstwach (z ponownym dopasowaniem)
    dla modeli M3, BYM2 i M6 oraz liczy sumaryczne ELPD po hrabstwach.
    """
    counties = dane_mod["counties"]
    n_counties = len(counties)
    hr_z_danymi = sorted(set(dane_mod["county"].tolist()))

    rng = np.random.default_rng(seed)
    perm_hr = rng.permutation(hr_z_danymi)
    foldy_hr = np.array_split(perm_hr, n_splits)

    # Przypisanie każdego hrabstwa z danymi do numeru foldu 0..K-1
    hr_to_fold = np.full(n_counties, -1, dtype=int)
    for fold_id, tab_hr in enumerate(foldy_hr):
        for h_idx in tab_hr:
            hr_to_fold[h_idx] = fold_id

    dom_fold = hr_to_fold[dane_mod["county"]]
    y_all = dane_mod["y"]
    county_all = dane_mod["county"]
    floor_all = dane_mod["floor"]

    modele_cv = ["M3", "BYM2", "M6"]
    elpd_hrabstw_po_modelu: dict[str, dict[int, float]] = {m: {} for m in modele_cv}

    for fold_id in range(n_splits):
        maska_val = dom_fold == fold_id
        maska_tr = ~maska_val
        dane_tr = _podzbior_danych_modelu(dane_mod, maska_tr)

        y_val = y_all[maska_val]
        c_val = county_all[maska_val]
        f_val = floor_all[maska_val]

        # Dopasowania dla fold_id (używamy lżejszej liczby próbek do CV, jak w wskazówkach)
        m3_tr = zbuduj_m3_niescentrowany(dane_tr)
        with m3_tr:
            id_m3 = pm.sample(
                draws=600, tune=600, chains=4, target_accept=0.90,
                random_seed=seed + fold_id, progressbar=False
            )

        bym2_tr = zbuduj_bym2(dane_tr, W, s_bym2, z_uranem=True)
        with bym2_tr:
            id_bym2 = pm.sample(
                draws=600, tune=600, chains=4, target_accept=0.95,
                random_seed=seed + fold_id, progressbar=False
            )

        m6_tr = zbuduj_m6_gp(dane_tr, xy_km, ell_params)
        with m6_tr:
            id_m6 = pm.sample(
                draws=600, tune=600, chains=4, target_accept=0.99,
                random_seed=seed + fold_id, progressbar=False
            )

        for nazwa_m, id_m in [("M3", id_m3), ("BYM2", id_bym2), ("M6", id_m6)]:
            a_s = id_m.posterior["a"].to_numpy().reshape(-1, n_counties)
            beta_s = id_m.posterior["beta"].to_numpy().reshape(-1)
            sig_s = id_m.posterior["sigma_y"].to_numpy().reshape(-1)
            S = len(sig_s)

            mu_val = a_s[:, c_val] + beta_s[:, None] * f_val[None, :]
            log_pdf_domy = norm.logpdf(y_val[None, :], loc=mu_val, scale=sig_s[:, None])
            # log p(y_i | y_tr) dla każdego domu walidacyjnego
            lpd_domy = logsumexp(log_pdf_domy, axis=0) - np.log(S)

            # Sumujemy po hrabstwach należących do tego foldu walidacyjnego
            for h_idx in foldy_hr[fold_id]:
                m_h = c_val == h_idx
                if np.any(m_h):
                    elpd_hrabstw_po_modelu[nazwa_m][int(h_idx)] = float(np.sum(lpd_domy[m_h]))

    wiersze = []
    for nazwa_m in modele_cv:
        wartosci = np.array(list(elpd_hrabstw_po_modelu[nazwa_m].values()), dtype=np.float64)
        k_hr = len(wartosci)
        suma_elpd = float(np.sum(wartosci))
        se_elpd = float(np.sqrt(k_hr * np.var(wartosci, ddof=1)))
        wiersze.append(
            {
                "model": nazwa_m,
                "cv5_elpd_hrabstwa": suma_elpd,
                "cv5_se": se_elpd,
                "cv5_srednio_na_hrabstwo": float(np.mean(wartosci)),
            }
        )

    df_cv = pd.DataFrame(wiersze).sort_values("cv5_elpd_hrabstwa", ascending=False)
    najlepszy = df_cv["cv5_elpd_hrabstwa"].iloc[0]
    df_cv["delta_elpd"] = df_cv["cv5_elpd_hrabstwa"] - najlepszy
    return df_cv


def rysuj_krzywa_korelacji_gp(
    idata_gp: az.InferenceData,
    dist_stats: dict[str, float],
    out_dir: Path,
) -> None:
    """
    Rysuje funkcję korelacji całkowitej w M6:
      corr(r) = k(r) / (eta^2 + sigma_e^2), gdzie k(r) = eta^2 * (1 + sqrt(3)*r/ell) * exp(-sqrt(3)*r/ell)
    wraz z pasmem 89% oraz zaznaczoną typową odległością sąsiadów.
    """
    ell_s = idata_gp.posterior["ell"].to_numpy().ravel()
    eta_s = idata_gp.posterior["eta"].to_numpy().ravel()
    sige_s = idata_gp.posterior["sigma_e"].to_numpy().ravel()

    r_max = max(250.0, 1.3 * dist_stats["q90"])
    r_grid = np.linspace(0.0, r_max, 250)

    # (S, len(r_grid))
    w = np.sqrt(3.0) * r_grid[None, :] / ell_s[:, None]
    k_r = (eta_s[:, None] ** 2) * (1.0 + w) * np.exp(-w)
    var_calk = (eta_s[:, None] ** 2) + (sige_s[:, None] ** 2)
    corr_samples = k_r / var_calk

    med = np.median(corr_samples, axis=0)
    lo = np.quantile(corr_samples, 0.055, axis=0)
    hi = np.quantile(corr_samples, 0.945, axis=0)

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.plot(r_grid, med, color="#1f77b4", lw=2.0, label="Mediana korelacji")
    ax.fill_between(r_grid, lo, hi, color="#1f77b4", alpha=0.22, label="Przedział 89%")

    typ_d = dist_stats["mediana"]
    ax.axvline(
        typ_d,
        color="#eb6834",
        linestyle="--",
        lw=1.5,
        label=f"Mediana odległości sąsiadów ({typ_d:.1f} km)",
    )
    ax.set_xlabel("Odległość między środkami hrabstw r [km]")
    ax.set_ylabel(r"Korelacja $k(r) / (\eta^2 + \sigma_e^2)$")
    ax.set_title("Funkcja korelacji przestrzennej w modelu GP (Matérn 3/2)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "gp_funkcja_korelacji.png", dpi=200)
    plt.close(fig)


#Analiza decyzji i oczekiwana wartość pełnej informacji (EVPI)

def _e_min_lognormal(mu: np.ndarray, sigma: np.ndarray, c: float) -> np.ndarray:
    """
    Dla R ~ LogNormal(mu, sigma^2) (z obsługą broadcastingu po próbkach a posteriori)
    liczy E[min(R, c)] = E[R * 1(R <= c)] + c * P(R > c).
    """
    log_c = np.log(c)
    # E[R * 1(R <= c)] = exp(mu + 0.5*sigma^2) * Phi((log(c) - mu - sigma^2) / sigma)
    er_trunc = np.exp(mu + 0.5 * (sigma ** 2)) * norm.cdf((log_c - mu - sigma ** 2) / sigma)
    p_gt_c = 1.0 - norm.cdf((log_c - mu) / sigma)
    return er_trunc + c * p_gt_c


def oblicz_straty_i_evpi_z_rozkadu(
    mu: np.ndarray,
    sigma: np.ndarray,
    lam: float,
    c_r: float = 2000.0,
    c_m: float = 50.0,
) -> dict[str, np.ndarray | float]:
    """
    Dla rozkładu predykcyjnego R (mieszaniny rozkładów log-normalnych po próbkach a posteriori,
    gdzie oś 0 to próbki a posteriori, a kolejne osie to hrabstwa/domy) liczy:
      - L_a (nic nie robić): lambda * E[R]
      - L_b (remediacja bez pomiaru): c_r + lambda * E[min(R, 2)]
      - L_c (pomiar, potem remediacja dla R > R*): c_m + lambda * E[min(R, R*)]
      - L_epa (zawsze pomiar, remediacja dla R > 4): c_m + lambda * E[min(R, 4)]
      - EVPI = min(L_a, L_b) - lambda * E[min(R, R*)]  (ponieważ bez informacji strata to min(L_a, L_b),
        a z pełną informacją E_R[min(lam*R, c_r + lam*min(R, 2))] = lam * E[min(R, R*)])
      - L_opt = min(L_a, L_b, L_c)
      - Rozkład nadwyżki (L_epa - L_opt) rozbity na:
          * nadwyzka_prog: L_epa - L_c (różnica progu 4 zamiast R*)
          * nadwyzka_pomiar: L_c - L_opt (zbędny koszt pomiaru, gdy optymalne jest 'nic' lub 'remediacja')
    """
    r_star = 2.0 + c_r / lam

    # Wartości oczekiwane warunkowe na pojedynczą próbkę a posteriori
    e_r_samples = np.exp(mu + 0.5 * (sigma ** 2))
    e_min2_samples = _e_min_lognormal(mu, sigma, 2.0)
    e_min4_samples = _e_min_lognormal(mu, sigma, 4.0)
    e_min_rstar_samples = _e_min_lognormal(mu, sigma, r_star)

    # Najpierw uśredniamy po próbkach a posteriori (mieszanina rozkładów!)
    L_a = lam * np.mean(e_r_samples, axis=0)
    L_b = c_r + lam * np.mean(e_min2_samples, axis=0)
    L_c = c_m + lam * np.mean(e_min_rstar_samples, axis=0)
    L_epa = c_m + lam * np.mean(e_min4_samples, axis=0)

    strata_bez_info = np.minimum(L_a, L_b)
    strata_z_pelna_info = lam * np.mean(e_min_rstar_samples, axis=0)
    evpi = strata_bez_info - strata_z_pelna_info

    # Decyzja optymalna: 0 = "nic", 1 = "pomiar", 2 = "remediacja"
    macierz_strat = np.stack([L_a, L_c, L_b], axis=-1)  # kolejność: nic (0), pomiar (1), remediacja (2)
    decyzja_opt = np.argmin(macierz_strat, axis=-1)
    L_opt = np.min(macierz_strat, axis=-1)

    nadwyzka_prog = L_epa - L_c
    nadwyzka_pomiar = L_c - L_opt

    return {
        "R_star": float(r_star),
        "L_a": L_a,
        "L_b": L_b,
        "L_c": L_c,
        "L_epa": L_epa,
        "L_opt": L_opt,
        "EVPI": evpi,
        "decyzja_opt": decyzja_opt,
        "nadwyzka_prog": nadwyzka_prog,
        "nadwyzka_pomiar": nadwyzka_pomiar,
    }


def strata_zrealizowana_dla_decyzji(
    decyzja: np.ndarray | int,
    R_obs: np.ndarray,
    lam: float,
    c_r: float = 2000.0,
    c_m: float = 50.0,
) -> np.ndarray:
    """
    Liczy zrealizowaną stratę dla znanego (zmierzonego na piętrze) stężenia R_obs
    i przypisanej decyzji: 0 = "nic", 1 = "pomiar", 2 = "remediacja".
    """
    r_star = 2.0 + c_r / lam
    dec = np.asarray(decyzja)

    strata_nic = lam * R_obs
    strata_rem = c_r + lam * np.minimum(R_obs, 2.0)
    strata_pom = np.where(
        R_obs <= r_star,
        c_m + lam * R_obs,
        c_m + c_r + lam * np.minimum(R_obs, 2.0),
    )

    return np.where(dec == 0, strata_nic, np.where(dec == 1, strata_pom, strata_rem))


def przeprowadz_analize_decyzji(
    zestaw: ZestawRadon,
    dane_mod: dict,
    modele_wszystkie: dict[str, az.InferenceData],
    model_koncowy: str,
    out_dir: Path,
) -> None:
    """Wykonuje pełną analizę decyzji z Zadania 8.2 dla wariantów lambda=250 i lambda=2000."""
    counties = dane_mod["counties"]
    n_counties = len(counties)
    c_r = 2000.0
    c_m = 50.0

    print("\n" + "=" * 84)
    print("ZADANIE 8.2: ANALIZA DECYZYJNA I OCZEKIWANA WARTOŚĆ PEŁNEJ INFORMACJI (EVPI)")
    print("=" * 84)

    for lam, etykieta_lam in [(250.0, "niepalący (lambda=250)"), (2000.0, "palący (lambda=2000)")]:
        r_star = 2.0 + c_r / lam
        print(f"  - {etykieta_lam:<26}: R* = {r_star:.2f} pCi/L (vs poziom EPA = {zestaw.opis.action_level:.1f} pCi/L)")

    #Decyzje w hrabstwach (parter, floor=1) dla modeli M1, M3, BYM2 i M6
    modele_dec = ["M1", "M3", "BYM2", "M6"]
    wiersze_liczba_dec = []
    decyzje_koncowe_hrabstw: dict[float, pd.Series] = {}
    nadwyzki_koncowe_hrabstw: dict[float, dict[str, np.ndarray]] = {}

    for lam in (250.0, 2000.0):
        for nazwa_m in modele_dec:
            idata_m = modele_wszystkie[nazwa_m]
            a_s = idata_m.posterior["a"].to_numpy().reshape(-1, n_counties)
            if "b" in idata_m.posterior:
                b_s = idata_m.posterior["b"].to_numpy().reshape(-1, n_counties)
            else:
                beta_1d = idata_m.posterior["beta"].to_numpy().reshape(-1)
                b_s = np.repeat(beta_1d[:, None], n_counties, axis=1)
            sig_s = idata_m.posterior["sigma_y"].to_numpy().reshape(-1)

            # Parter: mu = a_j + beta_j * 1, sigma = sigma_y
            mu_parter = a_s + b_s
            res_dec = oblicz_straty_i_evpi_z_rozkadu(
                mu_parter, sig_s[:, None], lam=lam, c_r=c_r, c_m=c_m
            )
            d_opt = res_dec["decyzja_opt"]

            wiersze_liczba_dec.append(
                {
                    "lambda": int(lam),
                    "model": nazwa_m,
                    "nic (0)": int(np.sum(d_opt == 0)),
                    "pomiar (1)": int(np.sum(d_opt == 1)),
                    "remediacja (2)": int(np.sum(d_opt == 2)),
                }
            )

            if nazwa_m == model_koncowy:
                decyzje_koncowe_hrabstw[lam] = pd.Series(d_opt, index=counties)
                nadwyzki_koncowe_hrabstw[lam] = {
                    "L_opt": res_dec["L_opt"],
                    "nadwyzka_prog": res_dec["nadwyzka_prog"],
                    "nadwyzka_pomiar": res_dec["nadwyzka_pomiar"],
                }

    df_liczby_dec = pd.DataFrame(wiersze_liczba_dec)
    print("\n  Liczba hrabstw z każdą decyzją optymalną (parter, wg modelu):")
    print(df_liczby_dec.to_string(index=False))
    df_liczby_dec.to_csv(out_dir / "liczba_decyzji_modele.csv", index=False)

    # Mapy decyzji optymalnych dla modelu końcowego (lambda=250 oraz lambda=2000)
    granice = load_boundaries(Path(zestaw.opis.meta["path"]) if (zestaw.opis.meta and "path" in zestaw.opis.meta) else "przyklad/granice.geojson") if False else load_boundaries(
        next(p for p in [Path("przyklad/granice.geojson"), Path("data/przyklad/granice.geojson")] if p.exists())
        if not (Path(out_dir).parent.parent / "granice.geojson").exists()
        else (Path(out_dir).parent.parent / "granice.geojson")
    )
    # Bezpieczniejsze wczytanie granic bezpośrednio z katalogu danych jeśli istnieje
    for kandydat in [
        Path(out_dir).resolve().parents[2] / "data" / "zestawy" / Path(out_dir).resolve().parent.name / "granice.geojson",
        Path(out_dir).resolve().parents[2] / "zestawy" / Path(out_dir).resolve().parent.name / "granice.geojson",
        Path(out_dir).resolve().parents[2] / "przyklad" / "granice.geojson",
    ]:
        if kandydat.is_file():
            granice = load_boundaries(kandydat)
            break

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, lam, tytul in [
        (axes[0], 250.0, f"Decyzje optymalne ({model_koncowy}, niepalący λ=250)"),
        (axes[1], 2000.0, f"Decyzje optymalne ({model_koncowy}, palący λ=2000)"),
    ]:
        draw_map(
            ax,
            granice,
            decyzje_koncowe_hrabstw[lam],
            categories=["nic", "pomiar", "remediacja"],
            colors=["#9a9994", "#2a78d6", "#eb6834"],
            title=tytul,
        )
    fig.tight_layout()
    fig.savefig(out_dir / f"mapy_decyzji_{model_koncowy.lower()}.png", dpi=200)
    plt.close(fig)

    # 2. Ocena reguł decyzyjnych na test.csv (dla każdego domu testowego wg jego hrabstwa i piętra)
    df_train = zestaw.jako_dataframe_uczace()
    df_test = zestaw.jako_dataframe_testowe()
    hr_train_set = set(df_train["county"].unique())
    maska_nowe_test = (~df_test["county"].isin(hr_train_set)).to_numpy()

    test_c_idx = np.array([zestaw.indeks_hrabstwa[c] for c in df_test["county"]], dtype=np.int64)
    test_f_idx = df_test["floor_code"].to_numpy(dtype=np.int64)
    R_test = df_test["radon"].to_numpy(dtype=np.float64)

    for lam, etykieta_lam in [(250.0, "lambda_250"), (2000.0, "lambda_2000")]:
        r_star = 2.0 + c_r / lam
        zrealizowane_straty: dict[str, np.ndarray] = {}

        for nazwa_m, idata_m in modele_wszystkie.items():
            if nazwa_m == "M0":
                a_1d = idata_m.posterior["a"].to_numpy().reshape(-1)
                a_s = np.repeat(a_1d[:, None], n_counties, axis=1)
            else:
                a_s = idata_m.posterior["a"].to_numpy().reshape(-1, n_counties)

            if "b" in idata_m.posterior:
                b_s = idata_m.posterior["b"].to_numpy().reshape(-1, n_counties)
            else:
                beta_1d = idata_m.posterior["beta"].to_numpy().reshape(-1)
                b_s = np.repeat(beta_1d[:, None], n_counties, axis=1)
            sig_s = idata_m.posterior["sigma_y"].to_numpy().reshape(-1)

            # Rozkład predykcyjny dla konkretnego hrabstwa i piętra każdego domu testowego: (S, N_test)
            mu_domy = a_s[:, test_c_idx] + b_s[:, test_c_idx] * test_f_idx[None, :]
            res_domy = oblicz_straty_i_evpi_z_rozkadu(
                mu_domy, sig_s[:, None], lam=lam, c_r=c_r, c_m=c_m
            )
            dec_domy = res_domy["decyzja_opt"]
            zrealizowane_straty[f"Model {nazwa_m}"] = strata_zrealizowana_dla_decyzji(
                dec_domy, R_test, lam=lam, c_r=c_r, c_m=c_m
            )

        # Reguły bazowe i wyrocznia
        zrealizowane_straty["Zawsze nic"] = strata_zrealizowana_dla_decyzji(
            np.zeros_like(R_test, dtype=int), R_test, lam=lam, c_r=c_r, c_m=c_m
        )
        zrealizowane_straty["Zawsze pomiar"] = strata_zrealizowana_dla_decyzji(
            np.ones_like(R_test, dtype=int), R_test, lam=lam, c_r=c_r, c_m=c_m
        )
        # Reguła EPA: zawsze zmierz, remediacja gdy R > 4
        zrealizowane_straty["Reguła EPA (R>4)"] = np.where(
            R_test > zestaw.opis.action_level,
            c_m + c_r + lam * np.minimum(R_test, 2.0),
            c_m + lam * R_test,
        )
        # Wyrocznia (zna R bez pomiaru): wybiera minimum z 'nic' i 'remediacja'
        zrealizowane_straty["Wyrocznia (zna R)"] = np.minimum(
            lam * R_test, c_r + lam * np.minimum(R_test, 2.0)
        )

        strata_epa_all = zrealizowane_straty["Reguła EPA (R>4)"]
        strata_epa_nowe = strata_epa_all[maska_nowe_test]

        wiersze_test_dec = []
        for nazwa_reg, s_vec in zrealizowane_straty.items():
            diff_all = s_vec - strata_epa_all
            se_diff_all = float(np.std(diff_all, ddof=1) / np.sqrt(len(diff_all)))

            s_nowe = s_vec[maska_nowe_test]
            diff_nowe = s_nowe - strata_epa_nowe
            se_diff_nowe = float(np.std(diff_nowe, ddof=1) / np.sqrt(len(diff_nowe)))

            wiersze_test_dec.append(
                {
                    "regula": nazwa_reg,
                    "strata_srednia_all": float(np.mean(s_vec)),
                    "diff_vs_epa_all": float(np.mean(diff_all)),
                    "se_diff_all": se_diff_all,
                    "strata_srednia_nowe": float(np.mean(s_nowe)),
                    "diff_vs_epa_nowe": float(np.mean(diff_nowe)),
                    "se_diff_nowe": se_diff_nowe,
                }
            )

        df_test_dec = pd.DataFrame(wiersze_test_dec)
        print(f"\n  Zrealizowane straty na test.csv ({etykieta_lam}, R*={r_star:.2f}):")
        print(df_test_dec.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        df_test_dec.to_csv(out_dir / f"decyzje_test_{etykieta_lam}.csv", index=False)

    # 3. Krzywa wrażliwości odsetka hrabstw z każdą decyzją względem lambda (50 .. 5000)
    a_konc = modele_wszystkie[model_koncowy].posterior["a"].to_numpy().reshape(-1, n_counties)
    if "b" in modele_wszystkie[model_koncowy].posterior:
        b_konc = modele_wszystkie[model_koncowy].posterior["b"].to_numpy().reshape(-1, n_counties)
    else:
        beta_1d = modele_wszystkie[model_koncowy].posterior["beta"].to_numpy().reshape(-1)
        b_konc = np.repeat(beta_1d[:, None], n_counties, axis=1)
    sig_konc = modele_wszystkie[model_koncowy].posterior["sigma_y"].to_numpy().reshape(-1)
    mu_parter_konc = a_konc + b_konc

    siatka_lam = np.linspace(50.0, 5000.0, 80)
    udzial_nic = []
    udzial_pomiar = []
    udzial_remediacja = []
    nadwyzka_prog_sr = []
    nadwyzka_pomiar_sr = []

    for l_val in siatka_lam:
        r_res = oblicz_straty_i_evpi_z_rozkadu(
            mu_parter_konc, sig_konc[:, None], lam=float(l_val), c_r=c_r, c_m=c_m
        )
        d_vec = r_res["decyzja_opt"]
        udzial_nic.append(100.0 * np.mean(d_vec == 0))
        udzial_pomiar.append(100.0 * np.mean(d_vec == 1))
        udzial_remediacja.append(100.0 * np.mean(d_vec == 2))
        nadwyzka_prog_sr.append(float(np.mean(r_res["nadwyzka_prog"])))
        nadwyzka_pomiar_sr.append(float(np.mean(r_res["nadwyzka_pomiar"])))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(siatka_lam, udzial_nic, color="#9a9994", lw=2.0, label="nic")
    axes[0].plot(siatka_lam, udzial_pomiar, color="#2a78d6", lw=2.0, label="pomiar")
    axes[0].plot(siatka_lam, udzial_remediacja, color="#eb6834", lw=2.0, label="remediacja")
    axes[0].axvline(1000.0, color="black", linestyle=":", lw=1.2, label="λ = 1000 (R* = 4)")
    axes[0].set_xlabel(r"Koszt zdrowotny $\lambda$ [USD / pCi/L]")
    axes[0].set_ylabel("Odsetek hrabstw [%]")
    axes[0].set_title(f"Decyzje w funkcji λ ({model_koncowy}, parter)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(siatka_lam, nadwyzka_prog_sr, color="#c0392b", lw=2.0, label="L_EPA - L_c (próg 4 vs R*)")
    axes[1].plot(siatka_lam, nadwyzka_pomiar_sr, color="#2a78d6", lw=2.0, label="L_c - L_opt (zbędny pomiar)")
    axes[1].axhline(c_m, color="gray", linestyle="--", lw=1.2, label=f"Koszt pomiaru c_m = {c_m:.0f} USD")
    axes[1].set_xlabel(r"Koszt zdrowotny $\lambda$ [USD / pCi/L]")
    axes[1].set_ylabel("Średnia nadwyżka straty nad L_opt [USD]")
    axes[1].set_title("Rozkład nadwyżki reguły EPA nad decyzją optymalną")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "wrazliwosc_decyzji_i_epa.png", dpi=200)
    plt.close(fig)

def uruchom_etap8(
    katalog_zestawu: str | Path,
    katalog_etap2: str | Path = "wyniki_etap2",
    katalog_etap3: str | Path = "wyniki_etap3",
    katalog_etap6: str | Path = "wyniki_etap6",
    katalog_wyjsciowy: str | Path = "wyniki_etap8",
) -> None:
    zestaw = wczytaj_zestaw(katalog_zestawu)
    dane_mod = zestaw.przygotuj_dane_modelu()
    dir2 = Path(katalog_etap2)
    dir3 = Path(katalog_etap3)
    dir6 = Path(katalog_etap6)
    out_dir = Path(katalog_wyjsciowy)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Wczytanie modeli z wcześniejszych etapów
    idata_m0 = az.from_netcdf(dir2 / "m0_idata.nc")
    idata_m1 = az.from_netcdf(dir2 / "m1_idata.nc")
    idata_m2 = az.from_netcdf(dir2 / "m2_idata.nc")
    idata_m3 = az.from_netcdf(dir3 / "m3_idata.nc")
    idata_m4 = az.from_netcdf(dir3 / "m4_idata.nc")
    idata_bym2 = az.from_netcdf(dir6 / "bym2_idata.nc")

    W = zbuduj_macierz_sasiedztwa(zestaw)
    s_bym2 = oblicz_wspolczynnik_skalujacy_bym2(W)

    # Proces gaussowski (M6)
    print("=" * 84)
    print("ZADANIE 8.1: PROCES GAUSSOWSKI (MODEL M6 — MATÉRN 3/2)")
    print("=" * 84)

    xy_km = oblicz_wspolrzedne_km(zestaw)
    dist_stats = rozklad_odleglosci_sasiadow_km(zestaw, xy_km)
    print(
        "  - Odległości między środkami sąsiednich hrabstw [km]: "
        f"min={dist_stats['min']:.1f}, q10={dist_stats['q10']:.1f}, "
        f"mediana={dist_stats['mediana']:.1f}, średnia={dist_stats['srednia']:.1f}, "
        f"q90={dist_stats['q90']:.1f}, max={dist_stats['max']:.1f}"
    )

    ell_params = pm.find_constrained_prior(
        pm.InverseGamma,
        lower=20.0,
        upper=400.0,
        init_guess={"alpha": 3.0, "beta": 150.0},
        mass=0.95,
    )
    print(f"  - Dobre parametry InverseGamma dla skali długości ell [km]: {ell_params}")

    t0 = time.perf_counter()
    idata_m6 = probkuj_m6_z_ochrona(dane_mod, xy_km, ell_params, draws=1000, tune=1000, seed=2026)
    czas_m6 = time.perf_counter() - t0
    sprawdz_diagnostyke("M6 (GP Matérn 3/2)", idata_m6)
    print(f"  - Czas próbkowania M6: {czas_m6:.1f} s")
    idata_m6.to_netcdf(out_dir / "m6_idata.nc")

    ell_s = idata_m6.posterior["ell"].to_numpy().ravel()
    eta_s = idata_m6.posterior["eta"].to_numpy().ravel()
    sige_s = idata_m6.posterior["sigma_e"].to_numpy().ravel()
    g1_s = idata_m6.posterior["g1"].to_numpy().ravel()
    print(f"  - gamma_1 (M6):                    {formatuj_przedzial(g1_s, 3)}")
    print(f"  - skala długości ell [km]:         {formatuj_przedzial(ell_s, 1)}")
    print(f"  - amplituda GP eta:                {formatuj_przedzial(eta_s, 3)}")
    print(f"  - szum niezależny sigma_e:         {formatuj_przedzial(sige_s, 3)}")

    # Porównanie M6 z BYM2 i M3 (LOO po domach i po hrabstwach, test.csv)
    porownywane = {"M3": idata_m3, "BYM2": idata_bym2, "M6": idata_m6}
    df_loo_domy = bezpieczne_compare(porownywane)
    print("\n  Porównanie LOO po domach (M3, BYM2, M6):")
    print(df_loo_domy.to_string())
    df_loo_domy.to_csv(out_dir / "loo_domy_8_1.csv")

    df_train = zestaw.jako_dataframe_uczace()
    df_test = zestaw.jako_dataframe_testowe()
    kody_domow_train = df_train["county"].to_numpy()

    modele_c = {}
    print("\n  LOO po hrabstwach (M3, BYM2, M6):")
    for nazwa_m, id_m in porownywane.items():
        id_c, loo_c = loo_po_hrabstwach(id_m, kody_domow_train)
        modele_c[nazwa_m] = id_c
        elpd_v = float(getattr(loo_c, "elpd", getattr(loo_c, "elpd_loo", float("nan"))))
        se_v = float(getattr(loo_c, "se", float("nan")))
        n_k7 = int(np.sum(np.asarray(loo_c.pareto_k) > 0.7))
        print(f"    - {nazwa_m:<5}: elpd_loo = {elpd_v:>8.2f} (SE = {se_v:>5.2f}), hrabstwa z k > 0.7: {n_k7}")
    df_loo_hr = bezpieczne_compare(modele_c)
    df_loo_hr.to_csv(out_dir / "loo_hrabstwa_8_1.csv")

    # 5-krotna walidacja krzyżowa z podziałem po hrabstwach
    print("\n  5-krotna walidacja krzyżowa po hrabstwach (ponowne dopasowanie M3, BYM2, M6):")
    df_cv5 = walidacja_krzyzowa_5krotna_hrabstwa(
        zestaw, dane_mod, W, s_bym2, xy_km, ell_params, n_splits=5, seed=2026
    )
    print(df_cv5.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    df_cv5.to_csv(out_dir / "cv5_hrabstwa_8_1.csv", index=False)

    # Ocena na test.csv (znane i nowe hrabstwa)
    hr_train_set = set(df_train["county"].unique())
    maska_znane = df_test["county"].isin(hr_train_set).to_numpy()
    maska_nowe = ~maska_znane
    test_c_idx = np.array([zestaw.indeks_hrabstwa[c] for c in df_test["county"]], dtype=np.int64)
    test_f_idx = df_test["floor_code"].to_numpy(dtype=np.int64)
    y_test = df_test["y"].to_numpy(dtype=np.float64)
    n_counties = len(dane_mod["counties"])

    wiersze_test_8_1 = []
    for nazwa_m, id_m in porownywane.items():
        a_s = id_m.posterior["a"].to_numpy().reshape(-1, n_counties)
        beta_s = id_m.posterior["beta"].to_numpy().reshape(-1)
        sig_s = id_m.posterior["sigma_y"].to_numpy().reshape(-1)
        mu_t = a_s[:, test_c_idx] + beta_s[:, None] * test_f_idx[None, :]
        lpd_h = logsumexp(norm.logpdf(y_test[None, :], loc=mu_t, scale=sig_s[:, None]), axis=0) - np.log(len(sig_s))
        wiersze_test_8_1.append(
            {
                "model": nazwa_m,
                "lpd_znane": float(np.mean(lpd_h[maska_znane])),
                "lpd_nowe": float(np.mean(lpd_h[maska_nowe])),
                "lpd_razem": float(np.mean(lpd_h)),
            }
        )
    df_test_8_1 = pd.DataFrame(wiersze_test_8_1)
    print("\n  Średnia log-gęstość predykcyjna na test.csv (M3, BYM2, M6):")
    print(df_test_8_1.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    df_test_8_1.to_csv(out_dir / "test_lpd_8_1.csv", index=False)

    # Wykres funkcji korelacji GP oraz wspólne mapy a_j (GP vs BYM2)
    rysuj_krzywa_korelacji_gp(idata_m6, dist_stats, out_dir)

    granice = load_boundaries(Path(katalog_zestawu) / "granice.geojson")
    bez_danych = [c for c in dane_mod["counties"] if c not in hr_train_set]

    a_gp_med = np.median(idata_m6.posterior["a"].to_numpy().reshape(-1, n_counties), axis=0)
    a_bym2_med = np.median(idata_bym2.posterior["a"].to_numpy().reshape(-1, n_counties), axis=0)

    vmin_wsp = float(min(a_gp_med.min(), a_bym2_med.min()))
    vmax_wsp = float(max(a_gp_med.max(), a_bym2_med.max()))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    draw_map(
        axes[0],
        granice,
        pd.Series(a_gp_med, index=dane_mod["counties"]),
        cmap="YlOrRd",
        vmin=vmin_wsp,
        vmax=vmax_wsp,
        label="mediana a_j",
        mark=bez_danych,
        title="Model M6 (GP Matérn 3/2): a_j",
    )
    draw_map(
        axes[1],
        granice,
        pd.Series(a_bym2_med, index=dane_mod["counties"]),
        cmap="YlOrRd",
        vmin=vmin_wsp,
        vmax=vmax_wsp,
        label="mediana a_j",
        mark=bez_danych,
        title="Model BYM2: a_j",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "mapy_8_1_gp_vs_bym2_aj.png", dpi=200)
    plt.close(fig)

    # Wybór modelu końcowego wg LOO po domach wśród modeli kandydujących (M3, BYM2, M6)
    najlepszy_model_8_1 = str(df_loo_domy.index[0])
    print(f"\n  Model końcowy wybrany do analizy decyzji (wg LOO): {najlepszy_model_8_1}")

    modele_wszystkie = {
        "M0": idata_m0,
        "M1": idata_m1,
        "M3": idata_m3,
        "BYM2": idata_bym2,
        "M6": idata_m6,
    }
    przeprowadz_analize_decyzji(
        zestaw=zestaw,
        dane_mod=dane_mod,
        modele_wszystkie=modele_wszystkie,
        model_koncowy=najlepszy_model_8_1,
        out_dir=out_dir,
    )

    print(f"\nZapisano wszystkie wyniki, wykresy i mapy Etapu 8 w katalogu: {out_dir.resolve()}")


if __name__ == "__main__":
    sciezka = sys.argv[1] if len(sys.argv) > 1 else "przyklad"
    uruchom_etap8(sciezka)