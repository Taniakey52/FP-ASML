"""
Dashboard Peringatan Dini Lonjakan Harga Cabai Rawit Jawa Timur
Jalankan:  streamlit run 02_dashboard_streamlit.py
Syarat  :  sudah menjalankan 01_pipeline_final_project.py (menghasilkan folder hasil/)
           dan file panel_harga_jatim_clean.csv ada di folder yang sama.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

HERE = Path(__file__).parent
RES = HERE / "hasil"
st.set_page_config(page_title="Peringatan Dini Cabai Jatim", page_icon="🌶️", layout="wide")

MCOL = {"Split Conformal": "#8d99ae", "ACI": "#2e86ab", "VW-ACI": "#e4572e"}
rp = lambda x: "Rp " + f"{x:,.0f}".replace(",", ".")

st.markdown("""<style>
.hero{padding:1.6rem 2rem;border-radius:18px;background:linear-gradient(120deg,#7f1d1d 0%,#c2410c 50%,#f59e0b 100%);color:#fff;margin-bottom:1rem}
.hero h1{margin:0;font-size:2rem;color:#fff}.hero p{margin:.35rem 0 0;opacity:.92;font-size:1rem}
.card{padding:1rem 1.2rem;border-radius:14px;background:rgba(128,128,128,.12);border:1px solid rgba(128,128,128,.25);height:100%}
.card .k{font-size:.78rem;opacity:.7}.card .v{font-size:1.65rem;font-weight:700;line-height:1.3}
.tip{padding:.7rem 1rem;border-left:4px solid #e4572e;background:rgba(228,87,46,.08);border-radius:6px;font-size:.92rem;margin:.4rem 0 1rem}
</style>""", unsafe_allow_html=True)
card = lambda k, v, s="": f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="k">{s}</div></div>'
tip = lambda t: st.markdown(f'<div class="tip">💡 <b>Cara membaca:</b> {t}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ data
@st.cache_data
def load_raw(buf):
    d = pd.read_csv(buf)
    d["t"] = pd.to_datetime(d["Tanggal"], format="%d/%m/%Y")
    return d.sort_values(["Wilayah", "t"]).reset_index(drop=True)

@st.cache_data
def load_res():
    m = pd.read_csv(RES / "metrics.csv"); s = pd.read_csv(RES / "stream.csv", parse_dates=["date", "target_date"])
    tm = pd.read_csv(RES / "timing.csv"); cfg = json.load(open(RES / "config.json"))
    return m, s, tm, cfg

raw_path = next((p for p in (HERE / "panel_harga_jatim_clean.csv", Path("panel_harga_jatim_clean.csv")) if p.exists()), None)
if raw_path is None:
    up = st.sidebar.file_uploader("Unggah panel_harga_jatim_clean.csv", type="csv")
    if up is None:
        st.info("Letakkan panel_harga_jatim_clean.csv di folder ini atau unggah lewat sidebar."); st.stop()
    raw = load_raw(up)
else:
    raw = load_raw(raw_path)
has_res = (RES / "stream.csv").exists()
if has_res: metrics, stream, timing, cfg = load_res()

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 🌶️ Kontrol")
if has_res:
    model = st.sidebar.selectbox("Model titik", cfg["models"], index=len(cfg["models"]) - 1)
    hz = st.sidebar.selectbox("Horizon prakiraan (minggu)", cfg["horizons"], format_func=lambda x: f"{x} minggu")
    alpha = st.sidebar.selectbox("Target coverage", cfg["alphas"], index=1, format_func=lambda a: f"{int((1 - a) * 100)}%")
    st.sidebar.caption(f"Data s.d. {cfg['data_max_date']} · latih ≤ {cfg['train_end']} · uji > {cfg['val_end']}")
else:
    st.sidebar.warning("Folder hasil/ belum ada. Jalankan 01_pipeline_final_project.py dulu. Hanya tab Eksplorasi aktif.")

st.markdown("""<div class="hero"><h1>🌶️ Peringatan Dini Lonjakan Harga Cabai Rawit · Jawa Timur</h1>
<p>Prakiraan berbentuk <b>rentang</b> yang melebar otomatis saat harga liar · SVR vs TimeMixer · VW-ACI (inovasi tim)</p></div>""",
            unsafe_allow_html=True)

tabs = st.tabs(["🏠 Status Minggu Ini", "🔎 Eksplorasi Data", "🔮 Prakiraan & Interval", "📊 Perbandingan Metode", "📘 Metodologi"])

# ------------------------------------------------------------------ 1. status
with tabs[0]:
    if not has_res:
        st.info("Jalankan pipeline untuk melihat status peringatan.")
    else:
        live = stream[(stream.y.isna()) & (stream.model == model) & (stream.horizon == hz) & (stream.alpha == alpha)
                      & (stream.method == "VW-ACI") & (stream.date == stream.date.max())].copy()
        live["status"] = np.where(live.yhat > live.ambang, "🔴 Siaga", np.where(live.hi > live.ambang, "🟠 Waspada", "🟢 Aman"))
        n_s, n_w = (live.status.str.contains("Siaga")).sum(), (live.status.str.contains("Waspada")).sum()
        c = st.columns(4)
        c[0].markdown(card("Tanggal data terakhir", live.date.max().strftime("%d %b %Y"), f"prakiraan untuk {hz} minggu ke depan"), unsafe_allow_html=True)
        c[1].markdown(card("🔴 Siaga", f"{n_s} wilayah", "tebakan titik sudah di atas ambang"), unsafe_allow_html=True)
        c[2].markdown(card("🟠 Waspada", f"{n_w} wilayah", "hanya batas atas rentang melewati ambang"), unsafe_allow_html=True)
        r = metrics[(metrics.model == model) & (metrics.method == "VW-ACI") & (metrics.horizon == hz) & (metrics.alpha == alpha) & (metrics.regime == "all")].iloc[0]
        c[3].markdown(card("Coverage VW-ACI (uji)", f"{r.coverage:.1%}", f"target {1 - alpha:.0%} · onset recall {r.onset_recall:.0%}"), unsafe_allow_html=True)
        st.markdown("#### Rentang prakiraan vs ambang lonjakan")
        live = live.sort_values("hi", ascending=False)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=live.yhat, y=live.Wilayah, mode="markers", name="Prakiraan titik", marker=dict(size=11, color="#2e86ab"),
                                 error_x=dict(type="data", symmetric=False, array=live.hi - live.yhat, arrayminus=live.yhat - live.lo, thickness=4, width=0, color="#f59e0b")))
        fig.add_trace(go.Scatter(x=live.ambang, y=live.Wilayah, mode="markers", name="Ambang lonjakan (1,2×median 8 mgg)",
                                 marker=dict(symbol="line-ns-open", size=22, color="#e63946", line=dict(width=3))))
        fig.update_layout(height=420, xaxis_title="Harga (Rp/kg)", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, use_container_width=True)
        tip("Garis oranye = rentang prakiraan. Garis merah tegak = ambang lonjakan. Jika garis merah berada di dalam rentang oranye "
            "(atau di kirinya), batas atas melewati ambang -> alarm. Bola biru di kanan garis merah = tebakan titik pun sudah melewati ambang (Siaga).")
        show = live[["Wilayah", "status", "p", "yhat", "lo", "hi", "ambang"]].rename(columns={"p": "Harga sekarang", "yhat": "Prakiraan", "lo": "Batas bawah", "hi": "Batas atas", "ambang": "Ambang"})
        for k in show.columns[2:]: show[k] = show[k].map(rp)
        st.dataframe(show, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ 2. EDA
with tabs[1]:
    kom = st.selectbox("Komoditas", [c for c in raw.columns if c.startswith("Harga_")], format_func=lambda c: c.replace("Harga_", "").replace("_", " "))
    wil = st.multiselect("Wilayah", sorted(raw.Wilayah.unique()), default=["Kota Surabaya", "Kota Malang", "Kab. Banyuwangi"])
    sub = raw[raw.Wilayah.isin(wil)]
    fig = px.line(sub, x="t", y=kom, color="Wilayah", labels={"t": "", kom: "Rp/kg"})
    for e in ["2018-06-15", "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02", "2023-04-22", "2024-04-10", "2025-03-31", "2026-03-20"]:
        fig.add_vline(x=pd.Timestamp(e), line_dash="dot", line_color="rgba(200,60,60,.5)")
    fig.update_layout(height=380, margin=dict(t=10)); st.plotly_chart(fig, use_container_width=True)
    tip("Garis putus-putus merah = Idul Fitri. Perhatikan kenaikan level harga dari tahun ke tahun: pola lama tidak otomatis berlaku lagi, itulah mengapa interval harus adaptif.")

    a, b = st.columns(2)
    hm = raw.pivot_table(index=raw.t.dt.year, columns=raw.t.dt.month, values="Harga_Cabai_Rawit", aggfunc="mean")
    hm = hm.div(hm.mean(axis=1), axis=0)
    a.markdown("**Musiman cabai (relatif thd rata-rata tahun)**")
    a.plotly_chart(px.imshow(hm, color_continuous_scale="YlOrRd", aspect="auto", labels=dict(x="bulan", y="tahun", color="relatif")).update_layout(height=340, margin=dict(t=10)), use_container_width=True)
    sp = raw.pivot_table(index="Wilayah", columns=raw.t.dt.year, values="Lonjakan_h1", aggfunc="mean") * 100
    b.markdown("**% minggu lonjakan per wilayah & tahun**")
    b.plotly_chart(px.imshow(sp, color_continuous_scale="Reds", aspect="auto", text_auto=".0f", labels=dict(x="tahun", color="%")).update_layout(height=340, margin=dict(t=10)), use_container_width=True)

    parts = []
    for w, g in raw.groupby("Wilayah"):
        lp = np.log(g.Harga_Cabai_Rawit.ffill(limit=2))
        parts.append(pd.DataFrame({"vol": lp.diff().rolling(8, min_periods=4).std(), "err": (lp.shift(-1) - lp).abs()}))
    vv = pd.concat(parts).dropna(); vv["kelompok"] = pd.qcut(vv.vol, 5, labels=["1 tenang", "2", "3", "4", "5 liar"])
    c1, c2 = st.columns(2)
    c1.markdown("**Makin liar → makin besar kesalahan (motivasi VW-ACI)**")
    c1.plotly_chart(px.bar(vv.groupby("kelompok", observed=True).err.mean().reset_index(), x="kelompok", y="err", color="err", color_continuous_scale="Oranges",
                           labels={"err": "rata-rata |Δ log-harga|", "kelompok": "tingkat volatilitas"}).update_layout(height=320, margin=dict(t=10), coloraxis_showscale=False), use_container_width=True)
    cr = np.log(raw.pivot(index="t", columns="Wilayah", values="Harga_Cabai_Rawit")).diff().corr()
    c2.markdown("**Korelasi antar wilayah (perubahan log-harga)**")
    c2.plotly_chart(px.imshow(cr, color_continuous_scale="Blues", zmin=0, zmax=1, aspect="auto").update_layout(height=320, margin=dict(t=10)), use_container_width=True)
    tip("Kesalahan naik bersama volatilitas, tetapi hanya moderat (elastisitas jauh < 1), sehingga VW-ACI memakai elastisitas yang diestimasi, bukan normalisasi penuh. Korelasi antar wilayah tinggi, jadi satu model global untuk 9 wilayah masuk akal.")
    ms = (raw[[c for c in raw.columns if c.startswith("Harga_")]].isna().mean() * 100).reset_index(); ms.columns = ["Komoditas", "% bolong"]
    st.markdown("**Data bolong per komoditas**"); st.plotly_chart(px.bar(ms, x="% bolong", y="Komoditas", orientation="h").update_layout(height=220, margin=dict(t=10)), use_container_width=True)

# ------------------------------------------------------------------ 3. prakiraan
with tabs[2]:
    if not has_res:
        st.info("Jalankan pipeline dahulu.")
    else:
        c = st.columns([2, 2])
        w = c[0].selectbox("Wilayah ", sorted(stream.Wilayah.unique()), index=sorted(stream.Wilayah.unique()).index("Kota Surabaya") if "Kota Surabaya" in set(stream.Wilayah) else 0)
        ms_ = c[1].multiselect("Metode rentang", list(MCOL), default=["ACI", "VW-ACI"])
        d = stream[(stream.model == model) & (stream.horizon == hz) & (stream.alpha == alpha) & (stream.Wilayah == w)]
        fig = go.Figure()
        base = d[d.method == "VW-ACI"] if len(d[d.method == "VW-ACI"]) else d
        fig.add_trace(go.Scatter(x=base.target_date, y=base.y, name="Harga aktual", line=dict(color="#94a3b8", width=2.5)))
        for m_ in ms_:
            e = d[d.method == m_].sort_values("target_date"); col = MCOL[m_]
            fig.add_trace(go.Scatter(x=e.target_date, y=e.hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=e.target_date, y=e.lo, fill="tonexty", line=dict(width=0), name=f"Rentang {m_}",
                                     fillcolor=f"rgba({int(col[1:3], 16)},{int(col[3:5], 16)},{int(col[5:7], 16)},.25)"))
        e = base.sort_values("target_date")
        fig.add_trace(go.Scatter(x=e.target_date, y=e.yhat, name=f"Prakiraan {model}", line=dict(color="#4cc9f0", width=1.5, dash="dot")))
        fig.add_trace(go.Scatter(x=e.target_date, y=e.ambang, name="Ambang lonjakan", line=dict(color="#e63946", dash="dash")))
        sp_ = e[e.truth == 1]
        fig.add_trace(go.Scatter(x=sp_.target_date, y=sp_.y, mode="markers", name="Lonjakan sebenarnya", marker=dict(symbol="diamond", color="#f59e0b", size=7)))
        al = e[e.alarm == 1]
        fig.add_trace(go.Scatter(x=al.target_date, y=al.hi, mode="markers", name="Alarm (batas atas > ambang)", marker=dict(symbol="triangle-down", color="#e63946", size=8)))
        fig.update_layout(height=470, yaxis_title="Rp/kg", margin=dict(t=10), legend=dict(orientation="h", y=1.12), hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        tip("Pita berwarna = rentang prakiraan. Segitiga merah = alarm (batas atas melewati ambang). Berlian oranye = lonjakan yang benar-benar terjadi. "
            "Alarm yang muncul sebelum berlian = peringatan dini berhasil. Pita ACI biasa lebar merata; VW-ACI menyempit saat tenang dan melebar saat liar.")
        st.markdown("#### Coverage bergulir (13 minggu) vs target")
        h_ = d.assign(hit=((d.y >= d.lo) & (d.y <= d.hi)).astype(float)).dropna(subset=["y"])
        roll = h_.groupby(["method", "target_date"]).hit.mean().reset_index().sort_values("target_date")
        roll["cov"] = roll.groupby("method").hit.transform(lambda s: s.rolling(13, min_periods=6).mean())
        allr = stream[(stream.model == model) & (stream.horizon == hz) & (stream.alpha == alpha) & stream.y.notna()]
        allr = allr.assign(hit=((allr.y >= allr.lo) & (allr.y <= allr.hi)).astype(float)).groupby(["method", "target_date"]).hit.mean().reset_index().sort_values("target_date")
        allr["cov"] = allr.groupby("method").hit.transform(lambda s: s.rolling(13, min_periods=6).mean())
        f2 = px.line(allr, x="target_date", y="cov", color="method", color_discrete_map=MCOL, labels={"cov": "coverage", "target_date": ""})
        f2.add_hline(y=1 - alpha, line_dash="dash", line_color="#888", annotation_text=f"target {1 - alpha:.0%}")
        f2.update_layout(height=320, margin=dict(t=10), yaxis_range=[0.3, 1.02]); st.plotly_chart(f2, use_container_width=True)
        tip("Garis (semua wilayah) yang menempel pada target = rentang dapat dipercaya sepanjang waktu. Split Conformal merosot saat level harga bergeser naik; ACI dan VW-ACI menyesuaikan diri.")

# ------------------------------------------------------------------ 4. perbandingan
with tabs[3]:
    if not has_res:
        st.info("Jalankan pipeline dahulu.")
    else:
        sel = metrics[(metrics.regime == "all") & (metrics.horizon == hz) & (metrics.alpha == alpha)]
        v, a_ = sel[(sel.model == model) & (sel.method == "VW-ACI")], sel[(sel.model == model) & (sel.method == "ACI")]
        if len(v) and len(a_):
            v, a_ = v.iloc[0], a_.iloc[0]
            st.success(f"**{model}, h={hz}, target {1 - alpha:.0%}:** VW-ACI vs ACI biasa → lebar rentang {(v.width_rel / a_.width_rel - 1):+.0%}, "
                       f"Winkler {(v.winkler / a_.winkler - 1):+.0%}, coverage {v.coverage:.1%} vs {a_.coverage:.1%}, "
                       f"false-alarm {v.false_alarm_rate:.0%} vs {a_.false_alarm_rate:.0%}, kappa = {v.kappa:.2f}.")
        grid = st.columns(2)
        defs = [("coverage", "Coverage (garis = target)"), ("width_rel", "Lebar rentang relatif (kecil = tajam)"),
                ("winkler", "Winkler score (kecil = baik)"), ("onset_recall", "Onset recall (lonjakan baru yang tertangkap)")]
        for i, (k, ttl) in enumerate(defs):
            f = px.bar(sel, x="method", y=k, color="model", barmode="group", title=ttl, color_discrete_sequence=["#4cc9f0", "#f72585"])
            if k == "coverage": f.add_hline(y=1 - alpha, line_dash="dash", line_color="#888")
            f.update_layout(height=300, margin=dict(t=40, b=10), xaxis_title=""); grid[i % 2].plotly_chart(f, use_container_width=True)
        tip("Rentang ideal: coverage dekat target, lebar sekecil mungkin, Winkler kecil. Waspadai Split Conformal: coverage di bawah target berarti rentangnya 'terlihat tajam' hanya karena terlalu sempit.")
        st.markdown("#### Coverage saat tenang / sedang / liar (kebaruan analisis)")
        rg = metrics[(metrics.regime != "all") & (metrics.horizon == hz) & (metrics.alpha == alpha)]
        f = px.bar(rg, x="regime", y="coverage", color="method", barmode="group", facet_col="model", color_discrete_map=MCOL,
                   category_orders={"regime": ["tenang", "sedang", "liar"]})
        f.add_hline(y=1 - alpha, line_dash="dash", line_color="#888"); f.update_layout(height=340, margin=dict(t=30)); st.plotly_chart(f, use_container_width=True)
        tip("Metode ideal punya coverage mendekati target di ketiga regime. Jika batang 'liar' jauh di bawah target, rentang gagal justru saat peringatan paling dibutuhkan.")
        st.markdown("#### Akurasi tebakan titik (periode uji)")
        pt = metrics[(metrics.method == "Titik") & metrics.MAE.notna()]
        st.plotly_chart(px.bar(pt, x="horizon", y="MAE", color="model", barmode="group", labels={"horizon": "horizon (minggu)"}).update_layout(height=300, margin=dict(t=10)), use_container_width=True)
        st.dataframe(pt[["model", "horizon", "MAE", "RMSE", "MAPE", "R2"]].round(2), use_container_width=True, hide_index=True)
        st.markdown("#### Alarm: tebakan titik vs batas atas rentang")
        al_ = metrics[(metrics.model == model) & (metrics.horizon == hz) & (metrics.regime == "all") & metrics.f1.notna() & (metrics.alpha.isna() | (metrics.alpha == alpha))]
        st.dataframe(al_[["method", "precision", "recall", "f1", "false_alarm_rate", "onset_recall", "n_alarm"]].round(3), use_container_width=True, hide_index=True)
        tip("Alarm dari tebakan titik jarang salah tetapi sering terlambat (onset recall rendah). Alarm dari batas atas rentang menangkap lebih banyak lonjakan baru dengan ongkos lebih banyak alarm palsu. Itu trade-off yang perlu dibahas di laporan.")
        st.markdown("#### Efisiensi komputasi"); st.dataframe(timing.round(2), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ 5. metodologi
with tabs[4]:
    st.markdown("""
### Alur singkat
1. **Data:** panel mingguan 9 wilayah (2018–2026). **Lonjakan** = harga minggu depan > 1,2 × median 8 minggu terakhir.
2. **Pembagian waktu (tanpa diacak):** latih ≤ 2022 · validasi 2023–Jun 2024 · uji Jul 2024 →. Model dibekukan setelah latih.
3. **Metode titik:** **SVR** (baseline) dan **TimeMixer** (ICLR 2024; tren/musiman dicampur pada banyak skala waktu).
4. **Metode rentang (dijalankan online, minggu demi minggu):**
   - *Split Conformal*: satu lebar tetap.
   - *ACI* (Gibbs & Candès, 2021): `α_{t+1} = α_t + γ(α − err_t)`.
   - **VW-ACI (usulan):** skor kesalahan dinormalisasi `|y−ŷ| / (p·v^κ)`, dibobot kemiripan regime volatilitas dan kebaruan,
     lalu `α_t` diadaptasi seperti ACI. κ diestimasi dari data validasi.
5. **Alarm:** batas atas rentang > ambang lonjakan.

### Batasan yang jujur
- Komponen VW-ACI (normalisasi lokal, bobot non-exchangeable, ACI) sudah ada di literatur; kebaruan ada pada kombinasi dan penerapannya, dan harus dibuktikan lewat ablation.
- Keunggulan VW-ACI terutama tampak pada horizon pendek; pada horizon panjang elastisitas volatilitas mendekati nol.
- TimeMixer pada file pipeline adalah implementasi ringkas; verifikasi dengan Time-Series-Library resmi untuk hasil final.
- Beras, gula, dan minyak tidak dipakai karena data bolong 28–53%.
""")
