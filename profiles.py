"""Synthetic hourly input profiles for one year (8760 h).

All profiles are synthetic and fully reproducible (fixed seeds). They are designed to be
representative, not to reproduce any specific site.
"""
import numpy as np

CLIMATES = {
    # annual mean, seasonal amplitude, daily amplitude (K), noise sd (K)
    'hot': dict(Tmean=27.0, As=9.0, Ad=7.0, sd=1.5, cloud=0.15),
    'temperate': dict(Tmean=11.0, As=9.0, Ad=5.0, sd=2.0, cloud=0.40),
}


def make_profiles(climate='hot', seed=1, days=365):
    c = CLIMATES[climate]
    rng = np.random.default_rng(seed)
    H = days * 24
    t = np.arange(H)
    d = t // 24
    h = t % 24
    # ambient temperature: seasonal + daily cycle + AR(1) weather noise
    noise = np.zeros(H)
    e = rng.normal(0, c['sd'] * np.sqrt(1 - 0.97 ** 2), H)
    for i in range(1, H):
        noise[i] = 0.97 * noise[i - 1] + e[i]
    Tamb = (c['Tmean'] + c['As'] * np.cos(2 * np.pi * (d - 200) / 365.0)
            + c['Ad'] * np.cos(2 * np.pi * (h - 15) / 24.0) + noise)
    # irradiance (kW/m2): clear-sky bell modulated by season and daily cloudiness
    daylen = 12 + 2.5 * np.cos(2 * np.pi * (d - 172) / 365.0)
    sunrise = 12 - daylen / 2
    x = (h + 0.5 - sunrise) / daylen
    bell = np.where((x > 0) & (x < 1), np.sin(np.pi * np.clip(x, 0, 1)) ** 1.5, 0.0)
    peak = 0.85 + 0.15 * np.cos(2 * np.pi * (d - 172) / 365.0)
    cloud_day = np.clip(1 - c['cloud'] * rng.beta(1.2, 2.0, days) * 2, 0.15, 1.0)
    G = bell * peak * cloud_day[d]
    # commercial load (kW)
    weekday = (d % 7) < 5
    business = np.where((h >= 8) & (h < 19), 1.0, 0.0)
    business = np.convolve(business, np.ones(3) / 3, mode='same')
    load = (230.0 + 420.0 * business * np.where(weekday, 1.0, 0.35)
            + 12.0 * np.clip(Tamb - 22.0, 0, None) * np.where(weekday, 1.0, 0.6)
            + 6.0 * np.clip(14.0 - Tamb, 0, None)
            + rng.normal(0, 15.0, H))
    # PV (kW): 600 kWp with temperature derating
    Tcell = Tamb + 25.0 * G
    pv = 600.0 * G * (1 - 0.004 * (Tcell - 25.0))
    # time-of-use tariff ($/kWh)
    price = np.full(H, 0.14)
    price[(h >= 22) | (h < 6)] = 0.08
    price[((h >= 16) & (h < 21)) & weekday] = 0.28
    return dict(Tamb=Tamb, G=G, load=load, pv=pv, price=price, hour=h, day=d,
                weekday=weekday, H=H)


P_LIM = 620.0       # kW contracted grid-import limit (demand to be satisfied below this)
P_EXPORT = 0.03     # $/kWh feed-in price
