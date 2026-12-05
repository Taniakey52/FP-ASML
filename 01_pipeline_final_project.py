# %% [markdown]
# # Peringatan Dini Lonjakan Harga Cabai Rawit Jawa Timur
# **TimeMixer + Adaptive Conformal Inference Berbobot Volatilitas (VW-ACI)**
#
# File ini berformat "percent": bisa dijalankan sebagai skrip biasa (`python 01_pipeline_final_project.py`)
# ATAU dibuka sebagai notebook di VS Code / Jupyter / Colab (setiap `# %%` = satu sel).
#
# ## Cerita singkat (versi bayi)
# - Tukang ramal biasa bilang: "minggu depan cabai Rp 60.000" (satu angka).
# - Kita ubah jadi: "minggu depan antara Rp 52.000 dan Rp 71.000".
# - Saat harga lagi liar, rentang otomatis MELEBAR; saat tenang, MENYEMPIT.
# - Kalau batas atas rentang melewati ambang lonjakan (1,2 x median 8 minggu) -> ALARM.
#
# ## Metode yang dibandingkan (kelompok 2 orang -> minimal 3 metode)
# | # | Metode | Peran di tugas |
# |---|--------|----------------|
# | 1 | **SVR** | Baseline |
# | 2 | **TimeMixer** (Wang dkk., ICLR 2024) | Metode <= 5 tahun terakhir |
# | 3 | **VW-ACI** (dipasang di atas SVR / TimeMixer) | Inovasi orisinal tim |
#
# Kita juga memasang *Split Conformal* dan *ACI biasa* pada kedua model sebagai **pembanding adil (ablation)**,
# supaya terlihat sumbangan VW-ACI itu sendiri, bukan sekadar karena TimeMixer-nya bagus.
#
# ## Alur file ini
# 0. Konfigurasi -> 1. EDA -> 2. Rekayasa fitur -> 3. Pembagian data waktu -> 4. SVR -> 5. TimeMixer
# -> 6. Conformal (3 versi) -> 7. Evaluasi (titik, interval, alarm, efisiensi) -> 8. Analisis kebaruan -> 9. Ekspor ke dashboard

# %% [markdown]
# ## 0. Konfigurasi
# Semua angka yang bisa kamu ubah ada di sini. Tanggal pembagian data **tidak diacak** (ini data waktu).

# %%
import os, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support
from numpy.lib.stride_tricks import sliding_window_view

warnings.filterwarnings("ignore")
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[INFO] PyTorch belum terpasang -> TimeMixer dilewati. Pasang: pip install torch")

DATA_PATH = os.environ.get("DATA_PATH", "panel_harga_jatim_clean.csv")
OUT = Path(os.environ.get("OUT_DIR", "hasil")); (OUT / "fig").mkdir(parents=True, exist_ok=True)
SEED = 42
HORIZONS = [1, 2, 4]                 # prakiraan 1, 2, 4 minggu ke depan
MAX_H = 4
ALPHAS = [0.20, 0.10, 0.05]          # target coverage 80%, 90%, 95%
TRAIN_END, VAL_END = "2022-12-31", "2024-06-30"   # train | validasi+kalibrasi | test
SPIKE_MULT = 1.2                     # definisi lonjakan: harga > 1,2 x median 8 minggu
L = 24                               # panjang jendela riwayat TimeMixer (minggu)
N_SEEDS = int(os.environ.get("N_SEEDS", 3))
# parameter conformal
GAMMA = 0.03     # kecepatan adaptasi ACI
WIN = 52         # hanya pakai skor kesalahan 52 minggu terakhir
LAM = 0.985      # peluruhan bobot waktu (VW-ACI)
TAU = 0.6        # lebar kernel kemiripan volatilitas (VW-ACI)
np.random.seed(SEED)

def finish(name):
    plt.tight_layout(); plt.savefig(OUT / "fig" / f"{name}.png", dpi=130)
    plt.show() if "agg" not in matplotlib.get_backend().lower() else plt.close()

# %% [markdown]
# ## 1. Eksplorasi Data (EDA)
# Tujuan EDA: kenali datamu sebelum memodelkan. Kita menjawab 6 pertanyaan:
# 1. Berapa baris/kolom, periodenya, dan ada data bolong di mana?
# 2. Seperti apa pergerakan harga tiap wilayah?
# 3. Apakah ada pola musiman (misalnya menjelang Lebaran)?
# 4. Seberapa sering terjadi "lonjakan"?
# 5. **Apakah kesalahan tebakan memang membesar saat harga liar?** (ini alasan utama proyek kita)
# 6. Seberapa mirip antar wilayah?

# %%
raw = pd.read_csv(DATA_PATH)
raw["t"] = pd.to_datetime(raw["Tanggal"], format="%d/%m/%Y")
raw = raw.sort_values(["Wilayah", "t"]).reset_index(drop=True)
print("Bentuk data :", raw.shape)
print("Periode     :", raw.t.min().date(), "->", raw.t.max().date())
print("Wilayah     :", raw.Wilayah.nunique(), "|", raw.groupby("Wilayah").size().unique(), "minggu per wilayah")
sel = [c for c in raw.columns if c.startswith("Harga_")]
miss = raw[sel].isna().mean().sort_values(ascending=False) * 100
print("\nPersen data bolong per komoditas:\n", miss.round(1).to_string())
gap = raw.groupby("Wilayah").t.diff().dt.days.value_counts()
print("\nJarak antar tanggal (hari):", gap.to_dict())

# %% [markdown]
# **Cara membaca:** Cabai rawit dan bawang merah hampir lengkap, sedangkan beras/gula/minyak bolong 25-60%.
# Karena itu **cabai + bawang merah** dipakai sebagai fitur inti; tiga komoditas lain dibiarkan di luar model utama
# (bisa jadi analisis tambahan). Jarak tanggal hampir selalu 7 hari = data **mingguan**.

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for w, g in raw.groupby("Wilayah"):
    ax[0].plot(g.t, g.Harga_Cabai_Rawit, lw=.8, label=w)
ax[0].set_title("Harga cabai rawit per wilayah (Rp/kg)"); ax[0].legend(fontsize=6, ncol=3)
yr = raw.groupby(raw.t.dt.year).Harga_Cabai_Rawit.agg(["mean", "std"])
ax[1].bar(yr.index, yr["mean"], yerr=yr["std"], color="#e4572e", alpha=.8)
ax[1].set_title("Rata-rata & sebaran harga per tahun (ada kenaikan level -> data tidak stasioner)")
finish("eda_01_harga")

# %% [markdown]
# **Cara membaca:** Harga naik-turun tajam dan **levelnya naik dari tahun ke tahun** (2021+ jauh lebih tinggi).
# Artinya pola lama tidak otomatis berlaku di masa depan (*distribution shift*) -> inilah kenapa interval harus **adaptif**.

# %%
EID = pd.to_datetime(["2018-06-15", "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02",
                      "2023-04-22", "2024-04-10", "2025-03-31", "2026-03-20"])
raw["bulan"] = raw.t.dt.month
heat = raw.pivot_table(index=raw.t.dt.year, columns="bulan", values="Harga_Cabai_Rawit", aggfunc="mean")
heat = heat.div(heat.mean(axis=1), axis=0)           # relatif terhadap rata-rata tahun itu
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(heat.values, cmap="YlOrRd", aspect="auto"); plt.colorbar(im, label="harga relatif thd rata-rata tahun")
ax.set_xticks(range(12)); ax.set_xticklabels(range(1, 13)); ax.set_yticks(range(len(heat))); ax.set_yticklabels(heat.index)
ax.set_title("Pola musiman: bulan x tahun"); finish("eda_02_musiman")

# %% [markdown]
# **Cara membaca:** Warna lebih merah = harga bulan itu lebih tinggi dari rata-rata tahunnya. Kalau ada pita merah
# berulang di bulan tertentu, itu musiman. Kita menambahkan fitur *sin/cos minggu-dalam-tahun* dan
# *jarak ke Idul Fitri* agar model bisa menangkapnya.

# %%
raw["med8"] = raw.Median_8W_Cabai
raw["spike_h1"] = raw.Lonjakan_h1
print("Definisi lonjakan cocok dg kolom Lonjakan_h1? ->",
      ((raw.Target_Harga_h1 > SPIKE_MULT * raw.med8).astype(float)[raw.Lonjakan_h1.notna() & raw.med8.notna()]
       == raw.Lonjakan_h1[raw.Lonjakan_h1.notna() & raw.med8.notna()]).mean())
print("\nPersentase minggu 'lonjakan' (h=1) per tahun:\n", (raw.groupby(raw.t.dt.year).Lonjakan_h1.mean() * 100).round(1).to_string())
print("\nPer wilayah:\n", (raw.groupby("Wilayah").Lonjakan_h1.mean() * 100).round(1).to_string())

# %% [markdown]
# **Cara membaca:** Sekitar 27% minggu tergolong lonjakan -> kelas tidak terlalu timpang, jadi precision/recall/F1 bermakna.
# Definisi lonjakan kita **sama persis** dengan kolom di datamu: `harga minggu depan > 1,2 x median 8 minggu terakhir`.
#
# ### Pertanyaan kunci: apakah kesalahan membesar saat volatilitas tinggi?
# Volatilitas = simpangan baku perubahan log-harga 8 minggu terakhir. Kesalahan sederhana = |harga minggu depan - harga sekarang|.

# %%
tmp = []
for w, g in raw.groupby("Wilayah"):
    lp = np.log(g.Harga_Cabai_Rawit.ffill(limit=2))
    d = pd.DataFrame({"vol": lp.diff().rolling(8, min_periods=4).std(), "err": (lp.shift(-1) - lp).abs()})
    tmp.append(d)
tmp = pd.concat(tmp).dropna()
tmp["kelompok"] = pd.qcut(tmp.vol, 5, labels=["1 tenang", "2", "3", "4", "5 liar"])
gb = tmp.groupby("kelompok", observed=True).err.mean()
print("Korelasi volatilitas vs kesalahan:", round(tmp.vol.corr(tmp.err), 3))
_m = tmp[(tmp.vol > 0) & (tmp.err > 0)]
print("Elastisitas (kemiringan log-log kesalahan thd volatilitas):", round(np.polyfit(np.log(_m.vol), np.log(_m.err), 1)[0], 3),
      "-> 1 berarti kesalahan naik sebanding volatilitas; 0 berarti tidak terpengaruh")
print(gb.round(3).to_string())
fig, ax = plt.subplots(figsize=(6, 3.6)); gb.plot.bar(ax=ax, color="#2e86ab")
ax.set_ylabel("rata-rata |perubahan log-harga| minggu depan"); ax.set_title("Makin liar -> makin besar kesalahan (heteroskedastis)")
finish("eda_03_heteroskedastis")

# %% [markdown]
# **Cara membaca:** Batang kanan (liar) lebih tinggi dari batang kiri (tenang), jadi kesalahan prakiraan **tidak seragam**.
# Tetapi kenaikannya **moderat** (sekitar +35-40%, bukan berlipat-lipat), dan elastisitasnya jauh di bawah 1.
# Konsekuensi penting: normalisasi volatilitas penuh (membagi dengan v) akan *berlebihan*. Karena itu VW-ACI memakai
# **elastisitas kappa yang diestimasi dari data** (bagian 6), bukan menganggap kesalahan sebanding dengan volatilitas.
# Tulis ini di laporan apa adanya: ini justru temuan yang membuat metodenya masuk akal.

# %%
piv = raw.pivot(index="t", columns="Wilayah", values="Harga_Cabai_Rawit")
corr = np.log(piv).diff().corr()
print("Korelasi perubahan log-harga antar wilayah (rata-rata di luar diagonal):",
      round((corr.values.sum() - len(corr)) / (len(corr) ** 2 - len(corr)), 3))
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1); plt.colorbar(im)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=75, fontsize=7)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7); ax.set_title("Korelasi antar wilayah")
finish("eda_04_korelasi")

# %% [markdown]
# **Cara membaca:** Korelasi tinggi = wilayah bergerak serempak (pasar provinsi saling terhubung). Dua konsekuensi:
# (1) kita boleh melatih **satu model global** untuk 9 wilayah (data jadi 9x lebih banyak - penting untuk TimeMixer),
# (2) rata-rata perubahan se-provinsi bisa jadi fitur tambahan.

# %% [markdown]
# ## 2. Rekayasa fitur
# Semua fitur dihitung **hanya dari informasi sampai minggu t** (tidak boleh mengintip masa depan).
# Fitur dibuat *skala-bebas* (log-selisih), sehingga satu model bisa dipakai untuk semua wilayah.
#
# | Fitur | Arti sederhana |
# |---|---|
# | `r1,r2,r3,r4,r8` | harga sekarang vs 1/2/3/4/8 minggu lalu (momentum) |
# | `gap_med` | harga sekarang vs median 8 minggu (seberapa dekat ke ambang) |
# | `vol4, vol8` | volatilitas (seberapa liar) |
# | `b1, b4, b_gap` | pergerakan bawang merah |
# | `prov_r1, prov_r4` | rata-rata momentum seluruh wilayah |
# | `sin_w, cos_w, eid_w, pre_eid` | musiman & jarak ke Lebaran |
#
# **Target** = log(harga minggu t+h / harga minggu t). Prakiraan harga = harga sekarang x exp(prediksi).

# %%
FEATS = ["r1", "r2", "r3", "r4", "r8", "gap_med", "vol4", "vol8", "b1", "b4", "b_gap",
         "prov_r1", "prov_r4", "sin_w", "cos_w", "eid_w", "pre_eid"]

def build_panel(raw):
    rows, wins = [], []
    dates = np.sort(raw.t.unique()); wk_of = {d: i for i, d in enumerate(dates)}
    for w, g in raw.groupby("Wilayah", sort=False):
        g = g.sort_values("t").reset_index(drop=True).copy()
        p = g.Harga_Cabai_Rawit.ffill(limit=2); b = g.Harga_Bawang_Merah.ffill(limit=4)
        lp, lb = np.log(p), np.log(b)
        d = pd.DataFrame({"Wilayah": w, "date": g.t, "wk": g.t.map(wk_of), "p": p, "ambang": SPIKE_MULT * g.Median_8W_Cabai})
        for k in (1, 2, 3, 4, 8): d[f"r{k}"] = lp - lp.shift(k)
        d["gap_med"] = lp - np.log(g.Median_8W_Cabai)
        dl = lp.diff()
        d["vol4"] = dl.rolling(4, min_periods=3).std(); d["vol8"] = dl.rolling(8, min_periods=4).std()
        d["v"] = d.vol8.clip(lower=0.03)                       # volatilitas relatif (skala interval)
        d["b1"] = lb - lb.shift(1); d["b4"] = lb - lb.shift(4); d["b_gap"] = lb - lp
        woy = g.t.dt.isocalendar().week.astype(float).values
        d["sin_w"] = np.sin(2 * np.pi * woy / 52.18); d["cos_w"] = np.cos(2 * np.pi * woy / 52.18)
        # jarak (minggu) ke Idul Fitri terdekat, bertanda (negatif = sebelum Lebaran), dipotong -8..8
        d["eid_w"] = [np.clip(x[np.abs(x).argmin()], -8, 8) for x in ((t - EID).days.values / 7 for t in g.t)]
        d["pre_eid"] = ((d.eid_w < 0) & (d.eid_w >= -6)).astype(float)
        for h in range(1, MAX_H + 1):                           # target mentah (tidak di-ffill)
            y = g.Harga_Cabai_Rawit.shift(-h); d[f"y{h}"] = y; d[f"tr{h}"] = np.log(y) - lp
        d["ri"] = np.arange(len(d)); d["reg"] = 0
        # jendela riwayat untuk TimeMixer: [dlp, dlb, sin, cos, eid] sepanjang L minggu
        ch = np.column_stack([lp, lb, d.sin_w, d.cos_w, d.eid_w / 8]).astype(np.float32)
        padded = np.vstack([np.full((L - 1, ch.shape[1]), np.nan, np.float32), ch])
        W = sliding_window_view(padded, L, axis=0).transpose(0, 2, 1).copy()   # (T, L, C)
        W[:, :, 0] -= W[:, -1:, 0]; W[:, :, 1] -= W[:, -1:, 1]                   # relatif thd minggu terakhir
        wins.append(np.nan_to_num(W, nan=0.0)); rows.append(d)
    P = pd.concat(rows, ignore_index=True); XW = np.concatenate(wins)
    P["prov_r1"] = P.groupby("date").r1.transform("mean"); P["prov_r4"] = P.groupby("date").r4.transform("mean")
    P["reg"] = P.Wilayah.astype("category").cat.codes
    ok = (P.ri >= L - 1) & P[FEATS + ["p", "ambang", "v"]].notna().all(axis=1)
    return P[ok].reset_index(drop=True), XW[ok.values]

P, XW = build_panel(raw)
for h in range(1, MAX_H + 1):
    P[f"spike{h}"] = np.where(P[f"y{h}"].notna(), (P[f"y{h}"] > P.ambang).astype(float), np.nan)
N_REG = P.reg.nunique()
print("Baris model:", len(P), "| fitur:", len(FEATS), "| jendela TimeMixer:", XW.shape)

# %% [markdown]
# ## 3. Pembagian data berdasarkan waktu
# ```
# |------------- TRAIN (<= 2022) -------------|---- VALIDASI (2023 - Jun 2024) ----|---- TEST (Jul 2024 -> sekarang) ----|
#   latih model                                  setel parameter + kalibrasi awal     ujian akhir + simulasi "online"
# ```
# - Ada **embargo 4 minggu** di ujung train supaya target train tidak menyentuh periode validasi.
# - Model **dilatih sekali** pada train lalu dibekukan. Interval conformal yang menyesuaikan diri selama periode test
#   (inilah ujian "pola harga bergeser": level harga 2025-2026 jauh di atas masa train).

# %%
tr_end, va_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
P["split"] = np.where(P.date > va_end, "test", np.where(P.date > tr_end, "val", "train"))
emb = P.date <= tr_end - pd.Timedelta(weeks=MAX_H)
TEST_START_WK = int(P.loc[P.split == "test", "wk"].min())
print(P.groupby("split").agg(baris=("p", "size"), awal=("date", "min"), akhir=("date", "max")))

def point_metrics(y, yh):
    m = ~np.isnan(y); y, yh = y[m], yh[m]
    return dict(MAE=np.mean(np.abs(y - yh)), RMSE=np.sqrt(np.mean((y - yh) ** 2)), MAPE=np.mean(np.abs(y - yh) / y) * 100,
                R2=1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))

# %% [markdown]
# ## 4. Baseline: SVR
# **SVR (Support Vector Regression)** menarik garis/kurva yang "toleran": selisih kecil (< epsilon) dianggap bukan kesalahan.
# - `C`: seberapa keras menghukum kesalahan (besar = lebih ngotot, berisiko menghafal)
# - `epsilon`: lebar "zona toleransi"
# - `gamma`: seberapa lokal kurvanya (kernel RBF)
#
# Parameter dicari dengan **grid kecil** pada data validasi (bukan test). Pembanding tambahan: **Naive** = "harga minggu
# depan = harga sekarang" (kalau model rumit kalah dari ini, ada yang salah).

# %%
def fit_svr(h):
    tr = P[(P.split == "train") & emb & P[f"tr{h}"].notna()]; va = P[(P.split == "val") & P[f"tr{h}"].notna()]
    sc = StandardScaler().fit(tr[FEATS]); best = (np.inf, None)
    for C in (0.03, 0.1, 0.3, 1, 3):
        for eps in (0.02, 0.05, 0.1):
            for gm in (0.0003, 0.001, 0.003, 0.01):
                m = SVR(C=C, epsilon=eps, gamma=gm).fit(sc.transform(tr[FEATS]), tr[f"tr{h}"])
                pr = va.p * np.exp(m.predict(sc.transform(va[FEATS])))
                mae = np.mean(np.abs(va[f"y{h}"] - pr))
                if mae < best[0]: best = (mae, (C, eps, gm, m))
    print(f"  SVR h={h}: C={best[1][0]}, eps={best[1][1]}, gamma={best[1][2]} | MAE validasi={best[0]:,.0f}")
    return sc, best[1][3], best[1][:3]

pred = {"Naive": np.zeros((len(P), MAX_H)), "SVR": np.full((len(P), MAX_H), np.nan)}
timing, svr_params = [], {}
t0 = time.time()
for h in HORIZONS:
    sc, m, prm = fit_svr(h); svr_params[h] = prm
    t1 = time.time(); pred["SVR"][:, h - 1] = m.predict(sc.transform(P[FEATS])); t2 = time.time()
timing.append(dict(model="SVR", train_s=time.time() - t0 - (t2 - t1) * len(HORIZONS), predict_s=(t2 - t1) * len(HORIZONS), n_param="3 hiperparameter"))

# %% [markdown]
# ## 5. Metode SOTA: TimeMixer (Wang dkk., ICLR 2024)
# **Ide inti (versi bayi):** harga dilihat lewat 3 "kacamata": per minggu, per 2 minggu, per 4 minggu.
# 1. Tiap skala dipecah jadi **tren** (naik/turun pelan) + **musiman** (naik-turun cepat), pakai rata-rata bergerak.
# 2. Komponen musiman dicampur dari skala halus ke kasar (*bottom-up*), tren dari kasar ke halus (*top-down*).
#    Blok ini bernama **PDM (Past-Decomposable-Mixing)**.
# 3. Tiap skala punya "peramal" sendiri, hasilnya dirata-rata (**FMM, Future-Multipredictor-Mixing**).
#
# Di bawah ini adalah implementasi **ringkas (TimeMixer-lite)** dalam PyTorch agar file ini mandiri.
# Untuk laporan final, **sangat disarankan** memverifikasinya dengan implementasi resmi
# (github.com/thuml/Time-Series-Library, model `TimeMixer`) dan menyebutkan perbedaan arsitekturnya.
# Satu model memprediksi sekaligus h=1..4 (*direct multi-horizon*), dan dirata-rata dari beberapa seed agar stabil.

# %%
if HAS_TORCH:
    class Decomp(nn.Module):                       # pecah jadi musiman + tren
        def __init__(s, k): super().__init__(); s.k = k
        def forward(s, x):
            xt = x.transpose(1, 2); pd_ = s.k // 2
            tr = F.avg_pool1d(F.pad(xt, (pd_, pd_), mode="replicate"), s.k, 1).transpose(1, 2)
            return x - tr, tr

    class TimeLinear(nn.Module):                   # mencampur informasi sepanjang sumbu waktu
        def __init__(s, tin, tout):
            super().__init__(); s.f = nn.Sequential(nn.Linear(tin, tout), nn.GELU(), nn.Linear(tout, tout))
        def forward(s, x): return s.f(x.transpose(1, 2)).transpose(1, 2)

    class PDM(nn.Module):                          # Past-Decomposable-Mixing
        def __init__(s, Ts, d, k, drop):
            super().__init__(); s.dec = Decomp(k)
            s.down = nn.ModuleList([TimeLinear(Ts[i], Ts[i + 1]) for i in range(len(Ts) - 1)])
            s.up = nn.ModuleList([TimeLinear(Ts[i + 1], Ts[i]) for i in range(len(Ts) - 1)])
            s.ffn = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop),
                                                 nn.Linear(2 * d, d)) for _ in Ts])
        def forward(s, xs):
            se, tr = map(list, zip(*[s.dec(x) for x in xs]))
            for i in range(len(xs) - 1): se[i + 1] = se[i + 1] + s.down[i](se[i])          # musiman: halus -> kasar
            for i in range(len(xs) - 2, -1, -1): tr[i] = tr[i] + s.up[i](tr[i + 1])        # tren: kasar -> halus
            return [x + s.ffn[i](se[i] + tr[i]) for i, x in enumerate(xs)]

    class TimeMixerLite(nn.Module):
        def __init__(s, C, L=24, H=4, d=32, n_scales=3, n_blocks=2, k=5, drop=0.1):
            super().__init__(); s.Ts = [L // 2 ** i for i in range(n_scales)]
            s.embed = nn.Linear(C, d)
            s.blocks = nn.ModuleList([PDM(s.Ts, d, k, drop) for _ in range(n_blocks)])
            s.heads = nn.ModuleList([nn.Linear(T * d, H) for T in s.Ts])                    # FMM: satu peramal per skala
        def forward(s, x):                                                                  # x: (B, L, C)
            xs = [s.embed(x)]
            for _ in range(len(s.Ts) - 1): xs.append(F.avg_pool1d(xs[-1].transpose(1, 2), 2).transpose(1, 2))
            for b in s.blocks: xs = b(xs)
            return sum(hd(z.flatten(1)) for hd, z in zip(s.heads, xs)) / len(xs)

    def train_tm(Xtr, Ytr, Xva, Yva, seed, epochs=80, patience=12, bs=64):
        torch.manual_seed(seed); np.random.seed(seed)
        model = TimeMixerLite(Xtr.shape[2], Xtr.shape[1], MAX_H)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        T = lambda a: torch.tensor(np.nan_to_num(a), dtype=torch.float32)
        M = lambda a: torch.tensor(~np.isnan(a), dtype=torch.float32)
        Xt, Yt, Mt, Xv, Yv, Mv = T(Xtr), T(Ytr), M(Ytr), T(Xva), T(Yva), M(Yva)
        loss_fn = lambda p, y, m: (((p - y) ** 2) * m).sum() / m.sum().clamp(min=1)
        best, bad, state = np.inf, 0, None
        for ep in range(epochs):
            model.train(); perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), bs):
                j = perm[i:i + bs]; opt.zero_grad(); loss_fn(model(Xt[j]), Yt[j], Mt[j]).backward(); opt.step()
            model.eval()
            with torch.no_grad(): vl = loss_fn(model(Xv), Yv, Mv).item()
            if vl < best - 1e-5: best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience: break
        model.load_state_dict(state); return model.eval(), best

    tcols = [f"tr{h}" for h in range(1, MAX_H + 1)]
    mtr = ((P.split == "train") & emb).values; mva = (P.split == "val").values
    ysd = np.nanstd(P.loc[mtr, tcols].values, axis=0)
    Ytr, Yva = P.loc[mtr, tcols].values / ysd, P.loc[mva, tcols].values / ysd
    t0 = time.time(); outs = []
    for sd in range(N_SEEDS):
        mdl, vl = train_tm(XW[mtr], Ytr, XW[mva], Yva, SEED + sd)
        t1 = time.time()
        with torch.no_grad(): outs.append(mdl(torch.tensor(XW, dtype=torch.float32)).numpy() * ysd)
        t2 = time.time(); print(f"  TimeMixer seed {sd}: loss validasi (terstandar) = {vl:.4f}")
    pred["TimeMixer"] = np.mean(outs, axis=0)
    timing.append(dict(model="TimeMixer", train_s=time.time() - t0 - (t2 - t1) * N_SEEDS, predict_s=(t2 - t1) * N_SEEDS,
                       n_param=f"{sum(p.numel() for p in mdl.parameters()):,} bobot x {N_SEEDS} seed"))
else:
    print("TimeMixer dilewati (PyTorch tidak ada).")

# %% [markdown]
# ## 6. Inovasi: Conformal Prediction -> ACI -> **VW-ACI**
# **Conformal prediction (versi bayi):** lihat seberapa meleset tebakan di masa lalu, lalu pakai "kemelesetan yang wajar"
# itu sebagai setengah lebar rentang. Jika 90% kemelesetan lama <= Rp 8.000, rentangnya prakiraan +/- Rp 8.000.
#
# Kita bandingkan tiga versi (semuanya "online": dijalankan minggu demi minggu, hanya memakai hasil yang **sudah diketahui**):
#
# | Versi | Cara kerja | Kelemahan |
# |---|---|---|
# | **Split Conformal** | satu lebar tetap dari periode validasi | tidak peduli volatilitas & pergeseran |
# | **ACI** (Gibbs & Candes, 2021) | tiap kali meleset, level `alpha_t` dikoreksi: `alpha_{t+1} = alpha_t + gamma(alpha - err_t)` | lebar masih sama untuk tenang vs liar |
# | **VW-ACI (usulan kita)** | ACI + skor kesalahan **dibagi volatilitas** + bobot kalibrasi mirip regime volatilitas & waktu | - |
#
# **VW-ACI rinci:**
# 1. Skor ternormalisasi `s_i = |y_i - yhat_i| / (p_i * v_i^kappa)` (v = volatilitas relatif). `kappa` (0..1) = **elastisitas volatilitas**,
#    diestimasi dari data validasi lewat regresi log-log. kappa=0 -> ACI biasa; kappa=1 -> normalisasi penuh. Dari EDA, kappa kecil.
# 2. Bobot tiap skor lama untuk prediksi sekarang: `w_i = LAM^(umur) x exp(-|log v_i - log v_sekarang| / TAU)`,
#    yaitu skor yang **lebih baru** dan dari **regime volatilitas yang mirip** dianggap lebih relevan
#    (ide *non-exchangeable conformal*, Barber dkk. 2023, dengan kernel volatilitas).
# 3. Kuantil berbobot pada level `1 - alpha_t`, dengan `alpha_t` diadaptasi seperti ACI.
# 4. Rentang = `yhat +/- q x p x v_sekarang^kappa`. **Alarm** bila batas atas > ambang lonjakan.
#
# *Catatan kejujuran untuk laporan:* komponen-komponennya (normalisasi lokal, pembobotan non-exchangeable, ACI) sudah ada di
# literatur; **kebaruan ada pada kombinasinya dengan kernel kemiripan volatilitas untuk peringatan dini harga pangan**,
# dan harus dibuktikan lewat ablation di bagian 7-8 (bukan diklaim begitu saja).

# %%
def wquantile(s, w, level):
    """Kuantil berbobot, massa 1 di +inf (koreksi sampel hingga). Jika level melewati data -> ekstrapolasi proporsional."""
    o = np.argsort(s); s, w = s[o], w[o]
    c = np.cumsum(w) / (w.sum() + 1.0)
    k = np.searchsorted(c, level, side="left")
    return s[k] if k < len(s) else s[-1] * max(1.0, level / max(c[-1], 1e-9))

def conformal_stream(d, yhat, h, alpha, method):
    """d: baris val+test+live urut waktu. method: 'static' | 'aci' | 'vwaci'. Mengembalikan lo, hi (NaN utk baris val)."""
    wk, reg, p, v, y = d.wk.values, d.reg.values, d.p.values, d.v.values, d.y.values
    known = wk + h; res = np.abs(y - yhat)
    # kappa = elastisitas volatilitas: kemiringan log(kesalahan relatif) ~ log(v) pada periode validasi (tanpa mengintip test)
    cal = (wk < TEST_START_WK) & ~np.isnan(res) & (res > 0)
    kappa = float(np.clip(np.polyfit(np.log(v[cal]), np.log(res[cal] / p[cal]), 1)[0], 0, 1)) if method == "vwaci" else 0.0
    sig = p * v ** kappa; sn = res / sig
    ev = wk >= TEST_START_WK; lo = np.full(len(d), np.nan); hi = lo.copy(); miss = lo.copy()
    a = np.full(N_REG, alpha); by_known = {}
    for i in np.where(ev & ~np.isnan(y))[0]: by_known.setdefault(known[i], []).append(i)
    static_lib = np.where((~ev) & ~np.isnan(res) & (known <= TEST_START_WK))[0]
    wk_eval = wk[ev]; idx_eval = np.where(ev)[0]
    for t in np.unique(wk_eval):
        if method != "static":
            for i in by_known.get(t, []): a[reg[i]] += GAMMA * (alpha - miss[i])      # umpan balik ACI
        if method == "static": lib = static_lib
        else: lib = np.where((known <= t) & (known > t - WIN) & ~np.isnan(res))[0]
        for i in idx_eval[wk_eval == t]:
            level = 1 - (alpha if method == "static" else a[reg[i]])
            if method == "vwaci":
                w = LAM ** (t - known[lib]) * np.exp(-np.abs(np.log(v[lib]) - np.log(v[i])) / TAU)
                half = wquantile(sn[lib], w, level) * sig[i]
            else:
                half = wquantile(res[lib], np.ones(len(lib)), level)
            lo[i], hi[i] = yhat[i] - half, yhat[i] + half
            if not np.isnan(y[i]): miss[i] = float(y[i] < lo[i] or y[i] > hi[i])
    return lo, hi, kappa

# %% [markdown]
# ## 7. Menjalankan semua kombinasi & evaluasi
# Kombinasi: model (SVR, TimeMixer) x metode interval (Split, ACI, VW-ACI) x horizon (1, 2, 4 minggu) x level (80/90/95%).
# Ukuran yang dilaporkan (sesuai poin 4 tugas: akurasi, efisiensi, interpretabilitas):
# - **Akurasi titik:** MAE, RMSE, MAPE, R2
# - **Kualitas interval:** *coverage* (target = 1 - alpha), lebar relatif, *Winkler score* (lebar + hukuman jika meleset),
#   dan coverage terpisah pada masa **tenang vs liar** (tertil volatilitas test)
# - **Kualitas alarm:** precision, recall, F1, *false-alarm rate*, dan **onset recall** (berapa % lonjakan *baru* yang terdeteksi)
# - **Efisiensi:** waktu latih & prediksi, jumlah parameter
# - **Interpretabilitas:** SVR (parameter sedikit), TimeMixer (kotak hitam, tapi memisahkan tren/musiman), interval = jelas dibaca ("batas atas")

# %%
def interval_metrics(d, alpha):
    m = d.y.notna(); x = d[m]
    cov = ((x.y >= x.lo) & (x.y <= x.hi)).astype(float)
    wid = (x.hi - x.lo) / x.p
    wink = (x.hi - x.lo) + 2 / alpha * (np.maximum(x.lo - x.y, 0) + np.maximum(x.y - x.hi, 0))
    return dict(coverage=cov.mean(), target=1 - alpha, width_rel=wid.mean(), winkler=wink.mean() / x.p.mean()), cov, x

def alarm_metrics(truth, alarm, onset):
    pr, rc, f1, _ = precision_recall_fscore_support(truth, alarm, average="binary", zero_division=0)
    return dict(precision=pr, recall=rc, f1=f1, false_alarm_rate=((alarm == 1) & (truth == 0)).sum() / max((truth == 0).sum(), 1),
                onset_recall=(alarm[onset == 1] == 1).mean() if (onset == 1).any() else np.nan, n_alarm=int(alarm.sum()))

models = [m for m in ("SVR", "TimeMixer") if m in pred]
base = P[P.split.isin(["val", "test"])].copy()
stream_parts, met_rows = [], []
t_start = time.time()
for h in HORIZONS:
    ycol, scol = f"y{h}", f"spike{h}"
    # --- akurasi titik (hanya periode test) ---
    te = (P.split == "test").values & P[ycol].notna().values
    for name in ["Naive"] + models:
        yh = P.p.values * np.exp(pred[name][:, h - 1])
        met_rows.append(dict(model=name, method="Titik", horizon=h, alpha=np.nan, regime="all", **point_metrics(P[ycol].values[te], yh[te])))
    for name in models:
        yh_all = (P.p * np.exp(pred[name][:, h - 1])).values
        d = base.assign(y=base[ycol], yhat=yh_all[base.index], truth=base[scol]).sort_values(["wk", "reg"])
        # onset = lonjakan baru (minggu target ini lonjakan, dan minggu sebelumnya (wilayah sama) bukan)
        prev = d.groupby("reg").truth.shift(1); d["onset"] = ((d.truth == 1) & (prev == 0)).astype(int)
        tq = d[d.split == "test"].v.quantile([1 / 3, 2 / 3]).values
        d["regime"] = np.where(d.v <= tq[0], "tenang", np.where(d.v <= tq[1], "sedang", "liar"))
        # alarm berbasis tebakan titik
        dt = d[d.split == "test"].copy(); dt["lo"], dt["hi"] = np.nan, np.nan
        mk = dt.y.notna()
        met_rows.append(dict(model=name, method="Titik", horizon=h, alpha=np.nan, regime="all",
                             **alarm_metrics(dt.truth[mk].astype(int).values, (dt.yhat[mk] > dt.ambang[mk]).astype(int).values, dt.onset[mk].values)))
        for alpha in ALPHAS:
            for meth, label in (("static", "Split Conformal"), ("aci", "ACI"), ("vwaci", "VW-ACI")):
                lo, hi, kp = conformal_stream(d.reset_index(drop=True), d.yhat.values, h, alpha, meth)
                e = d.assign(lo=lo, hi=hi); e = e[e.split == "test"].copy()
                e["alarm"] = (e.hi > e.ambang).astype(int); e["method"] = label
                im, cov, x = interval_metrics(e, alpha)
                xm = e[e.y.notna()]
                am = alarm_metrics(xm.truth.astype(int).values, xm.alarm.values, xm.onset.values)
                met_rows.append(dict(model=name, method=label, horizon=h, alpha=alpha, regime="all", kappa=kp if meth == "vwaci" else np.nan, **im, **am))
                for rg in ("tenang", "sedang", "liar"):          # coverage per regime volatilitas
                    xr = x[x.regime == rg]; cr = ((xr.y >= xr.lo) & (xr.y <= xr.hi)).mean()
                    met_rows.append(dict(model=name, method=label, horizon=h, alpha=alpha, regime=rg,
                                         coverage=cr, target=1 - alpha, width_rel=((xr.hi - xr.lo) / xr.p).mean()))
                keep = e[["Wilayah", "date", "wk", "p", "v", "ambang", "y", "yhat", "lo", "hi", "alarm", "truth", "regime", "method"]].copy()
                keep["model"], keep["horizon"], keep["alpha"] = name, h, alpha
                keep["target_date"] = keep.date + pd.Timedelta(weeks=h)
                stream_parts.append(keep)
    print(f"  horizon {h} selesai ({time.time() - t_start:.0f}s)")
metrics = pd.DataFrame(met_rows); stream = pd.concat(stream_parts, ignore_index=True)
metrics.to_csv(OUT / "metrics.csv", index=False); stream.to_csv(OUT / "stream.csv", index=False)
pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False)
json.dump(dict(train_end=TRAIN_END, val_end=VAL_END, horizons=HORIZONS, alphas=ALPHAS, gamma=GAMMA, win=WIN, lam=LAM, tau=TAU,
               spike_mult=SPIKE_MULT, svr=str(svr_params), models=models, data_max_date=str(raw.t.max().date())),
          open(OUT / "config.json", "w"), indent=1)

# %% [markdown]
# ### 7a. Akurasi titik (periode test)

# %%
pt = metrics[(metrics.method == "Titik") & metrics.MAE.notna()].pivot_table(index=["horizon", "model"], values=["MAE", "RMSE", "MAPE", "R2"])
print(pt.round(2).to_string())

# %% [markdown]
# **Cara membaca:** Semakin kecil MAE/RMSE/MAPE semakin akurat; R2 mendekati 1 lebih baik. Jika Naive sulit dikalahkan
# di h=1, itu wajar pada data harga mingguan (harga sekarang sudah informatif). Laporkan apa adanya; keunggulan model
# biasanya muncul di h=2 dan h=4.
#
# ### 7b. Kualitas interval - ringkasan untuk level 90%, h = 1

# %%
cols = ["model", "method", "coverage", "width_rel", "winkler", "precision", "recall", "f1", "false_alarm_rate", "onset_recall"]
tab = pd.concat([metrics[(metrics.regime == "all") & (metrics.alpha == 0.10) & (metrics.horizon == 1)],
                 metrics[(metrics.method == "Titik") & metrics.f1.notna() & (metrics.horizon == 1)]])[cols]
print(tab.round(3).to_string(index=False))

# %% [markdown]
# **Cara membaca:**
# - `coverage` harus mendekati 0,90. Jauh di bawah = rentang terlalu sempit (menyesatkan); jauh di atas = terlalu lebar (boros).
# - `width_rel` = lebar rentang relatif terhadap harga: semakin kecil semakin tajam, **asal coverage terjaga**.
# - `winkler` menggabungkan lebar dan hukuman jika meleset -> semakin kecil semakin baik.
# - `recall`/`onset_recall` = berapa lonjakan yang tertangkap; `false_alarm_rate` = alarm palsu pada minggu normal.
# - Baris `Titik` = alarm dari tebakan satu angka (alarm jika tebakan > ambang), sebagai pembanding.
#
# **Pelajaran penting dari data ini (dari run awal dengan SVR; cek ulang setelah TimeMixer ikut jalan):**
# 1. Alarm dari tebakan titik terlihat bagus di F1 dan jarang salah, tetapi **hampir selalu terlambat**: ia hanya menangkap
#    sebagian kecil lonjakan *baru* (onset recall rendah). Alarm dari batas atas interval menangkap sebagian besar lonjakan baru,
#    dengan ongkos lebih banyak alarm palsu. Inilah nilai tambah nyata dari pendekatan interval = *trade-off*, bukan keajaiban.
# 2. Split Conformal tampak punya F1 tinggi, tetapi coverage-nya di bawah target (rentang terlalu sempit saat harga bergeser naik),
#    jadi "bagus" itu semu.
# 3. VW-ACI mempertahankan coverage seperti ACI dengan rentang jauh lebih sempit di h=1. Untuk h=2 dan h=4 elastisitas kappa
#    mendekati 0, sehingga keunggulannya hilang. Laporkan ini sebagai batas klaim.
#
# ## 8. Analisis kebaruan: apakah VW-ACI lebih baik saat harga LIAR?
# Pertanyaan utama laporan. Kita bandingkan coverage pada masa **tenang / sedang / liar** (tertil volatilitas pada test).
# Metode ideal: coverage mendekati target di **ketiga** regime. Selisih |coverage_liar - coverage_tenang| = *conditional coverage gap* (kecil = bagus).

# %%
rg = metrics[(metrics.regime != "all") & (metrics.alpha == 0.10) & (metrics.horizon == 1)]
cmp_ = rg.pivot_table(index=["model", "method"], columns="regime", values="coverage")[["tenang", "sedang", "liar"]]
cmp_["gap_liar_vs_tenang"] = (cmp_["liar"] - cmp_["tenang"]).abs()
print(cmp_.round(3).to_string())
fig, ax = plt.subplots(figsize=(8, 4)); xs = np.arange(3); wd = 0.8 / max(len(cmp_), 1)
for k, ((m, me), r) in enumerate(cmp_.iterrows()):
    ax.bar(xs + k * wd, r[["tenang", "sedang", "liar"]].values, wd, label=f"{m} + {me}")
ax.axhline(0.9, color="k", ls="--", lw=1); ax.set_xticks(xs + 0.4 - wd / 2); ax.set_xticklabels(["tenang", "sedang", "liar"])
ax.set_ylim(0.4, 1); ax.set_title("Coverage per regime volatilitas (target 90%)"); ax.legend(fontsize=6, ncol=2)
finish("analisis_regime")

# %% [markdown]
# **Cara membaca & cara menulisnya di laporan:** tampilkan tabel ini sebagai bukti kebaruan. Tiga hasil yang mungkin, semuanya sah:
# 1. VW-ACI menjaga coverage di regime liar lebih baik daripada ACI -> klaim inovasi didukung.
# 2. VW-ACI sama saja dengan ACI -> laporkan jujur, bahas kenapa (mis. data terlalu sedikit untuk kernel volatilitas).
# 3. VW-ACI lebih baik di coverage tetapi rentangnya lebih lebar -> bahas *trade-off*.
#
# **Studi kasus (poin 5 tugas):** pilih satu lonjakan nyata (mis. menjelang Lebaran 2025/2026) dan lihat apakah alarm
# berbunyi sebelum harga melewati ambang. Dashboard (file 02) menyediakan grafiknya per wilayah.

# %% [markdown]
# ## 9. Ekspor untuk dashboard & ringkasan efisiensi

# %%
print(pd.DataFrame(timing).to_string(index=False))
print("\nFile hasil :", sorted(p.name for p in OUT.iterdir()))
print("Berikutnya  : streamlit run 02_dashboard_streamlit.py")

# %% [markdown]
# ## Catatan untuk laporan (templat 6-10 halaman)
# | Bagian laporan | Isi dari file ini |
# |---|---|
# | Pendahuluan | motivasi: grafik heteroskedastis (EDA #3), lonjakan 27% minggu |
# | Data | sumber data (**cantumkan sumber asli, mis. PIHPS - wajib bisa diverifikasi**), EDA #1,#2, pembagian waktu |
# | Metode | SVR, TimeMixer, Split/ACI/VW-ACI (bagian 4-6), rumus alpha_t dan bobot VW-ACI |
# | Hasil | tabel 7a (akurasi), 7b (interval & alarm), efisiensi |
# | Pembahasan | analisis regime (bagian 8) = kebaruan, studi kasus Lebaran, keterbatasan |
# | Referensi (>= 20, 80% <= 5 tahun) | mulai dari: TimeMixer (ICLR 2024); Gibbs & Candes (NeurIPS 2021); Zaffran dkk. (ICML 2022);
# Barber dkk. (Ann. Stat. 2023); Lei dkk. (JASA 2018); Angelopoulos & Bates (2023). **Cek ulang semua di Google Scholar** dan cari >= 14 artikel terbaru lain
# tentang peramalan harga pangan & conformal prediction deret waktu. |
