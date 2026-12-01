"""
Detektif Iklim Australia
Eksplorasi interaktif suhu maksimum rata-rata tahunan 112 stasiun cuaca Australia (1975-2019).
Jalankan:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Detektif Iklim Australia", page_icon="🌡️", layout="wide")

DATA_PATH = Path(__file__).with_name("AustralianAverageMaxTemp.csv")
BASE_END = 1989  # baseline anomali: 1975-1989
CENTER = dict(lat=-25.5, lon=134)
ZONA_ORDER = ["Tropis (utara)", "Subtropis", "Sedang (selatan)"]

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 12px 16px; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data
def load_data(src) -> pd.DataFrame:
    df = pd.read_csv(src)
    df["zona"] = pd.cut(
        df["lat"], bins=[-90, -33, -23.5, 90], labels=["Sedang (selatan)", "Subtropis", "Tropis (utara)"]
    ).astype(str)
    base = df[df["Year"] <= BASE_END].groupby("name")["Temp"].mean()
    df["anom"] = df["Temp"] - df["name"].map(base)
    return df


@st.cache_data
def station_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in df.groupby("name"):
        if g["Year"].nunique() < 10:
            continue
        r = stats.linregress(g["Year"], g["Temp"])
        rows.append(
            dict(
                name=name,
                lat=g["lat"].iloc[0],
                long=g["long"].iloc[0],
                elev=g["elev"].iloc[0],
                zona=g["zona"].iloc[0],
                rata2=g["Temp"].mean(),
                tren=r.slope * 10,  # °C per dekade
                p=r.pvalue,
            )
        )
    out = pd.DataFrame(rows)
    out["signifikan"] = np.where(out["p"] < 0.05, "Ya (p<0,05)", "Tidak")
    return out


def haversine(lat1, lon1, lat2, lon2):
    r = 6371
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def detrended(pv: pd.DataFrame) -> pd.DataFrame:
    res = pv.copy()
    for c in pv.columns:
        s = pv[c].dropna()
        k = np.polyfit(s.index, s.values, 1)
        res[c] = pv[c] - np.polyval(k, pv.index)
    return res


def stripes(years, vals, height=130):
    lim = float(np.nanmax(np.abs(vals)))
    fig = go.Figure(
        go.Bar(
            x=years,
            y=np.ones(len(years)),
            marker=dict(color=vals, colorscale="RdBu_r", cmin=-lim, cmax=lim, line=dict(width=0)),
            customdata=vals,
            hovertemplate="%{x}: %{customdata:+.2f} °C<extra></extra>",
        )
    )
    fig.update_layout(
        height=height, bargap=0, margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


# ----------------------------------------------------------------------------
# Muat data (file di folder yang sama, atau upload manual)
# ----------------------------------------------------------------------------
if DATA_PATH.exists():
    raw = load_data(DATA_PATH)
else:
    up = st.file_uploader("Unggah AustralianAverageMaxTemp.csv", type="csv")
    if up is None:
        st.info("Letakkan file CSV di folder yang sama dengan app.py, atau unggah di sini.")
        st.stop()
    raw = load_data(up)

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("🌡️ Filter")
y_min, y_max = int(raw["Year"].min()), int(raw["Year"].max())
years = st.sidebar.slider("Rentang tahun", y_min, y_max, (y_min, y_max))
zonas = st.sidebar.multiselect("Zona iklim (berdasarkan lintang)", ZONA_ORDER, default=ZONA_ORDER)
st.sidebar.caption(
    "Tropis: lintang di utara 23,5°S · Subtropis: 23,5–33°S · Sedang: di selatan 33°S.\n\n"
    f"Anomali dihitung terhadap rata-rata tiap stasiun pada 1975–{BASE_END}."
)

df = raw[(raw["Year"].between(*years)) & (raw["zona"].isin(zonas))]
if df.empty or df["Year"].nunique() < 10:
    st.warning("Pilih minimal 10 tahun dan 1 zona agar analisis tren bermakna.")
    st.stop()
st_stats = station_stats(df)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🌡️ Detektif Iklim Australia")
st.markdown(
    f"Menelusuri **{df['name'].nunique()} stasiun cuaca** dan **{df['Year'].nunique()} tahun** data suhu maksimum "
    "rata-rata. Pertanyaan utamanya: *seberapa cepat benua ini memanas, di mana paling terasa, "
    "dan faktor geografis apa yang paling menentukan?*"
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Gambaran besar", "Peta anomali", "Siapa paling cepat memanas?", "Lintang vs elevasi", "Kembaran iklim", "Data"]
)

# ----------------------------------------------------------------------------
# Tab 1: gambaran besar
# ----------------------------------------------------------------------------
with tab1:
    nat = df.groupby("Year").agg(temp=("Temp", "mean"), anom=("anom", "mean")).reset_index()
    r_all = stats.linregress(nat["Year"], nat["temp"])
    nat_ex = nat[nat["Year"] != 2019]
    r_ex = stats.linregress(nat_ex["Year"], nat_ex["temp"]) if len(nat_ex) > 3 else None
    top = nat.loc[nat["anom"].idxmax()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tren nasional", f"{r_all.slope * 10:+.2f} °C/dekade")
    c2.metric(
        "Tren tanpa 2019",
        f"{r_ex.slope * 10:+.2f} °C/dekade" if r_ex else "-",
        help="2019 adalah tahun ekstrem; angka ini menunjukkan seberapa besar ia menarik garis tren.",
    )
    c3.metric("Stasiun dengan tren naik signifikan", f"{(st_stats['signifikan'] != 'Tidak').mean():.0%}")
    c4.metric("Tahun terpanas", f"{int(top['Year'])}", f"{top['anom']:+.2f} °C vs baseline", delta_color="inverse")

    st.subheader("Warming stripes Australia")
    st.caption("Setiap garis = satu tahun. Biru lebih dingin dari baseline, merah lebih panas.")
    st.plotly_chart(stripes(nat["Year"], nat["anom"].values), width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=nat["Year"], y=nat["temp"], mode="lines+markers", name="Rata-rata nasional"))
    fig.add_trace(
        go.Scatter(
            x=nat["Year"], y=r_all.intercept + r_all.slope * nat["Year"], mode="lines",
            name="Garis tren", line=dict(dash="dash"),
        )
    )
    fig.add_annotation(x=top["Year"], y=nat.loc[nat["anom"].idxmax(), "temp"], text="Tahun terpanas", showarrow=True, ay=-40)
    fig.update_layout(height=380, yaxis_title="Suhu maks rata-rata (°C)", xaxis_title="Tahun", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Zona mana yang paling banyak berubah?")
    zn = df.groupby(["Year", "zona"])["anom"].mean().reset_index()
    fig = px.line(zn, x="Year", y="anom", color="zona", category_orders={"zona": ZONA_ORDER},
                  labels={"anom": "Anomali (°C)", "Year": "Tahun", "zona": "Zona"})
    fig.add_hline(y=0, line_dash="dot", opacity=0.5)
    fig.update_layout(height=360, legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------
# Tab 2: peta anomali
# ----------------------------------------------------------------------------
with tab2:
    d = df.dropna(subset=["anom"]).copy()
    d["sz"] = 1
    lim = max(float(d["anom"].abs().quantile(0.98)), 1.0)
    mode = st.radio("Mode", ["Satu tahun", "Animasi"], horizontal=True)
    common = dict(
        lat="lat", lon="long", color="anom", size="sz", size_max=11, hover_name="name",
        hover_data={"anom": ":+.2f", "Temp": ":.1f", "elev": True, "sz": False, "lat": False, "long": False},
        color_continuous_scale="RdBu_r", range_color=[-lim, lim], zoom=3, center=CENTER,
        labels={"anom": "Anomali °C", "Temp": "Suhu °C", "elev": "Elevasi (m)"},
    )
    if mode == "Satu tahun":
        yr = st.slider("Tahun", int(d["Year"].min()), int(d["Year"].max()), int(d["Year"].max()))
        fig = px.scatter_map(d[d["Year"] == yr], **common)
    else:
        fig = px.scatter_map(d.sort_values("Year"), animation_frame="Year", **common)
    fig.update_layout(map_style="carto-positron", height=620, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Merah = lebih panas dari rata-rata stasiun itu pada 1975–{BASE_END}; biru = lebih dingin.")

# ----------------------------------------------------------------------------
# Tab 3: ranking pemanasan
# ----------------------------------------------------------------------------
with tab3:
    left, right = st.columns([3, 2])
    with left:
        fig = px.scatter_map(
            st_stats.assign(sz=1), lat="lat", lon="long", color="tren", size="sz", size_max=11,
            hover_name="name", hover_data={"tren": ":+.2f", "rata2": ":.1f", "p": ":.3f", "sz": False, "lat": False, "long": False},
            color_continuous_scale="YlOrRd", zoom=3, center=CENTER, labels={"tren": "°C/dekade"},
        )
        fig.update_layout(map_style="carto-positron", height=520, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        n = st.slider("Jumlah stasiun ditampilkan", 5, 20, 10)
        rank = pd.concat([st_stats.nlargest(n, "tren"), st_stats.nsmallest(n, "tren")]).drop_duplicates("name")
        rank = rank.sort_values("tren")
        fig = px.bar(
            rank, x="tren", y="name", orientation="h", color="signifikan",
            color_discrete_map={"Ya (p<0,05)": "#c0392b", "Tidak": "#aaaaaa"},
            labels={"tren": "°C per dekade", "name": ""},
        )
        fig.update_layout(height=520, legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, width="stretch")

    best, worst = st_stats.loc[st_stats["tren"].idxmax()], st_stats.loc[st_stats["tren"].idxmin()]
    st.info(
        f"Pemanasan tercepat: **{best['name'].title()}** ({best['tren']:+.2f} °C/dekade). "
        f"Paling lambat: **{worst['name'].title()}** ({worst['tren']:+.2f} °C/dekade). "
        "Batang abu-abu berarti tren tidak signifikan secara statistik."
    )
    fig = px.box(st_stats, x="zona", y="tren", points="all", hover_name="name", category_orders={"zona": ZONA_ORDER},
                 labels={"tren": "Tren (°C/dekade)", "zona": "Zona"})
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------
# Tab 4: lintang vs elevasi
# ----------------------------------------------------------------------------
with tab4:
    s = st_stats
    X = np.column_stack([np.ones(len(s)), s["lat"], s["elev"]])
    beta, *_ = np.linalg.lstsq(X, s["rata2"].values, rcond=None)
    pred = X @ beta
    r2 = 1 - ((s["rata2"] - pred) ** 2).sum() / ((s["rata2"] - s["rata2"].mean()) ** 2).sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Korelasi lintang–suhu", f"{s['lat'].corr(s['rata2']):.2f}")
    c2.metric("Korelasi mentah elevasi–suhu", f"{s['elev'].corr(s['rata2']):.2f}")
    c3.metric("R² model lintang + elevasi", f"{r2:.2f}")
    st.markdown(
        f"Setiap **1° bergerak ke selatan** suhu turun sekitar **{abs(beta[1]):.2f} °C**, dan setiap "
        f"**+100 m elevasi** menurunkannya sekitar **{abs(beta[2]) * 100:.2f} °C** (setelah lintang diperhitungkan). "
        "Korelasi mentah elevasi tampak lemah karena stasiun dataran tinggi tersebar di banyak lintang; "
        "efeknya baru terlihat saat lintang dikendalikan (grafik kanan)."
    )
    a, b = st.columns(2)
    with a:
        fig = px.scatter(s, x="lat", y="rata2", color="elev", hover_name="name", color_continuous_scale="Viridis",
                         labels={"lat": "Lintang", "rata2": "Suhu maks rata-rata (°C)", "elev": "Elevasi (m)"},
                         title="Suhu vs lintang")
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")
    with b:
        Xl = np.column_stack([np.ones(len(s)), s["lat"]])
        res_t = s["rata2"] - Xl @ np.linalg.lstsq(Xl, s["rata2"].values, rcond=None)[0]
        res_e = s["elev"] - Xl @ np.linalg.lstsq(Xl, s["elev"].values, rcond=None)[0]
        pv = pd.DataFrame({"name": s["name"], "res_e": res_e, "res_t": res_t})
        fig = px.scatter(pv, x="res_e", y="res_t", hover_name="name",
                         labels={"res_e": "Elevasi (sisa setelah lintang, m)", "res_t": "Suhu (sisa setelah lintang, °C)"},
                         title="Efek elevasi setelah lintang dikendalikan")
        slope, icpt = np.polyfit(pv["res_e"], pv["res_t"], 1)
        xs = np.array([pv["res_e"].min(), pv["res_e"].max()])
        fig.add_trace(go.Scatter(x=xs, y=icpt + slope * xs, mode="lines", name="Garis regresi",
                                 line=dict(color="#c0392b", dash="dash")))
        fig.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Apakah tempat yang lebih tinggi memanas berbeda?")
    fig = px.scatter(s, x="elev", y="tren", color="zona", hover_name="name", category_orders={"zona": ZONA_ORDER},
                     labels={"elev": "Elevasi (m)", "tren": "Tren (°C/dekade)"})
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------
# Tab 5: kembaran iklim
# ----------------------------------------------------------------------------
with tab5:
    st.markdown("Pilih sebuah stasiun, lalu cari **kembaran iklimnya**: stasiun lain yang paling mirip.")
    names = sorted(st_stats["name"])
    c1, c2, c3 = st.columns([2, 2, 1])
    sel = c1.selectbox("Stasiun", names, index=names.index("CANBERRA AIRPORT") if "CANBERRA AIRPORT" in names else 0)
    mode = c2.radio(
        "Kemiripan berdasarkan",
        ["Pola naik-turun antar tahun", "Karakter suhu (rata-rata, tren, elevasi)"],
        horizontal=False,
    )
    k = c3.slider("Jumlah kembaran", 1, 8, 3)

    pvt = df.pivot_table(index="Year", columns="name", values="Temp")
    me = st_stats.set_index("name").loc[sel]
    if mode.startswith("Pola"):
        dt = detrended(pvt)
        score = dt.corr()[sel].drop(sel).dropna()
        twins = score.nlargest(k)
        tw = twins.rename("skor").to_frame()
        tw["keterangan"] = tw["skor"].map(lambda v: f"korelasi {v:.2f}")
    else:
        feats = st_stats.set_index("name")[["rata2", "tren", "elev"]]
        z = (feats - feats.mean()) / feats.std()
        dist = np.sqrt(((z - z.loc[sel]) ** 2).sum(axis=1)).drop(sel)
        twins = dist.nsmallest(k)
        tw = twins.rename("skor").to_frame()
        tw["keterangan"] = tw["skor"].map(lambda v: f"jarak {v:.2f}")

    info = st_stats.set_index("name")
    tw["jarak_km"] = [haversine(me["lat"], me["long"], info.loc[n, "lat"], info.loc[n, "long"]) for n in tw.index]
    tw["rata2"] = info.loc[tw.index, "rata2"]
    tw["tren"] = info.loc[tw.index, "tren"]

    m, t = st.columns([3, 2])
    with m:
        fig = go.Figure()
        for n in tw.index:
            fig.add_trace(go.Scattermap(
                lat=[me["lat"], info.loc[n, "lat"]], lon=[me["long"], info.loc[n, "long"]],
                mode="lines", line=dict(width=2, color="#e67e22"), hoverinfo="skip", showlegend=False,
            ))
        fig.add_trace(go.Scattermap(
            lat=info["lat"], lon=info["long"], mode="markers", marker=dict(size=7, color="#bbbbbb"),
            text=info.index, hoverinfo="text", name="Stasiun lain",
        ))
        fig.add_trace(go.Scattermap(
            lat=info.loc[tw.index, "lat"], lon=info.loc[tw.index, "long"], mode="markers",
            marker=dict(size=13, color="#e67e22"), text=tw.index, hoverinfo="text", name="Kembaran",
        ))
        fig.add_trace(go.Scattermap(
            lat=[me["lat"]], lon=[me["long"]], mode="markers", marker=dict(size=16, color="#c0392b"),
            text=[sel], hoverinfo="text", name="Terpilih",
        ))
        fig.update_layout(map=dict(style="carto-positron", center=CENTER, zoom=3), height=480,
                          margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
    with t:
        show = tw.reset_index().rename(columns={"index": "Stasiun", "name": "Stasiun"})
        show = show.rename(columns={"keterangan": "Kemiripan", "jarak_km": "Jarak (km)", "rata2": "Rata-rata (°C)", "tren": "Tren (°C/dek)"})
        st.dataframe(
            show[["Stasiun", "Kemiripan", "Jarak (km)", "Rata-rata (°C)", "Tren (°C/dek)"]].round(2),
            hide_index=True, width="stretch",
        )
        far = tw["jarak_km"].max()
        st.caption(f"Kembaran terjauh berjarak {far:,.0f} km dari {sel.title()}.")

    cmp_ = pvt[[sel, *tw.index]].reset_index().melt("Year", var_name="Stasiun", value_name="Temp").dropna()
    fig = px.line(cmp_, x="Year", y="Temp", color="Stasiun", labels={"Temp": "Suhu (°C)", "Year": "Tahun"})
    fig.update_layout(height=380, legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------
# Tab 6: data
# ----------------------------------------------------------------------------
with tab6:
    st.subheader("Ringkasan per stasiun")
    out = st_stats.drop(columns=["signifikan"]).round(3).sort_values("tren", ascending=False)
    st.dataframe(out, hide_index=True, width="stretch")
    st.download_button("Unduh ringkasan (CSV)", out.to_csv(index=False).encode(), "ringkasan_stasiun.csv", "text/csv")
    with st.expander("Data mentah (sesuai filter)"):
        st.dataframe(df.drop(columns=["anom"]), hide_index=True, width="stretch")