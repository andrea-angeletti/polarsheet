"""
Data Explorer — visualizzatore CSV/Parquet con Polars + Streamlit.

Polars fa il lavoro pesante (lettura, filtri, aggregazioni) in modo velocissimo
anche con milioni di righe. Solo il piccolo sottoinsieme che finisce nel grafico
viene convertito in pandas per compatibilita' con plotly/matplotlib.

Avvio locale:   streamlit run app.py
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import plotly.express as px
import polars as pl
import streamlit as st

st.set_page_config(page_title="Data Explorer", layout="wide", page_icon="📊")

# --------------------------------------------------------------------------- #
# Funzioni di caricamento (cache: si rieseguono solo se cambia l'input)
# --------------------------------------------------------------------------- #


@st.cache_data(show_spinner="Carico i dati con Polars…")
def load_bytes(data: bytes, name: str, sep: str) -> pl.DataFrame:
    """Legge un file caricato (in memoria) in un DataFrame Polars."""
    buf = io.BytesIO(data)
    lower = name.lower()
    if lower.endswith(".parquet"):
        return pl.read_parquet(buf)
    if lower.endswith((".tsv", ".txt")):
        return pl.read_csv(buf, separator="\t", infer_schema_length=10_000)
    return pl.read_csv(buf, separator=sep, infer_schema_length=10_000)


@st.cache_data(show_spinner="Carico i dati con Polars…")
def load_path(path: str, sep: str) -> pl.DataFrame:
    """Legge un file da percorso su disco (utile per file locali molto grandi)."""
    lower = path.lower()
    if lower.endswith(".parquet"):
        return pl.read_parquet(path)
    if lower.endswith((".tsv", ".txt")):
        return pl.read_csv(path, separator="\t", infer_schema_length=10_000)
    return pl.read_csv(path, separator=sep, infer_schema_length=10_000)


def numeric_cols(df: pl.DataFrame) -> list[str]:
    return [c for c, t in zip(df.columns, df.dtypes) if t.is_numeric()]


def apply_filter(df: pl.DataFrame, col: str, op: str, raw: str) -> pl.DataFrame:
    """Applica un filtro riga in modo lazy/veloce con l'espressione Polars."""
    if col not in df.columns or raw == "":
        return df
    expr = pl.col(col)
    is_num = df.schema[col].is_numeric()
    try:
        val: object = float(raw) if is_num else raw
    except ValueError:
        val = raw
    ops = {
        "==": expr == val,
        "!=": expr != val,
        ">": expr > val,
        ">=": expr >= val,
        "<": expr < val,
        "<=": expr <= val,
        "contiene": expr.cast(pl.Utf8).str.contains(str(raw)),
    }
    return df.filter(ops[op])


# --------------------------------------------------------------------------- #
# Sidebar — sorgente dati
# --------------------------------------------------------------------------- #

st.sidebar.title("📊 Data Explorer")
st.sidebar.caption("Polars + Streamlit")

source = st.sidebar.radio("Sorgente", ["Carica file", "Percorso su disco"])
sep = st.sidebar.selectbox(
    "Separatore CSV", [",", ";", "\\t", "|"], index=0,
    help="Ignorato per .parquet e .tsv",
)
sep = "\t" if sep == "\\t" else sep

df: pl.DataFrame | None = None
if source == "Carica file":
    up = st.sidebar.file_uploader("CSV / TSV / Parquet", type=["csv", "tsv", "txt", "parquet"])
    if up is not None:
        df = load_bytes(up.getvalue(), up.name, sep)
else:
    path = st.sidebar.text_input("Percorso file", placeholder="/data/aangeletti/dati.csv")
    if path:
        try:
            df = load_path(path, sep)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Errore lettura: {e}")

if df is None:
    st.title("📊 Data Explorer")
    st.info("Carica un file o inserisci un percorso dalla barra laterale per iniziare.")
    st.stop()

# --------------------------------------------------------------------------- #
# Filtri (nella sidebar, applicati con Polars)
# --------------------------------------------------------------------------- #

st.sidebar.divider()
st.sidebar.subheader("Filtro riga")
fcol = st.sidebar.selectbox("Colonna", ["(nessuno)"] + df.columns)
if fcol != "(nessuno)":
    fop = st.sidebar.selectbox("Operatore", ["==", "!=", ">", ">=", "<", "<=", "contiene"])
    fval = st.sidebar.text_input("Valore")
    df = apply_filter(df, fcol, fop, fval)

# --------------------------------------------------------------------------- #
# Tabs principali
# --------------------------------------------------------------------------- #

tab_data, tab_over, tab_plot = st.tabs(["📋 Dati", "🔎 Panoramica", "📈 Grafici"])

with tab_data:
    st.subheader("Tabella")
    c1, c2, c3 = st.columns(3)
    c1.metric("Righe", f"{df.height:,}")
    c2.metric("Colonne", df.width)
    c3.metric("Memoria (MB)", f"{df.estimated_size('mb'):.1f}")

    cols_show = st.multiselect("Colonne da mostrare", df.columns, default=df.columns)
    n_show = st.slider("Righe da visualizzare", 10, min(5000, df.height), min(200, df.height))
    st.dataframe(df.select(cols_show).head(n_show), use_container_width=True)

    st.download_button(
        "⬇️ Scarica dati filtrati (CSV)",
        data=df.write_csv().encode(),
        file_name="dati_filtrati.csv",
        mime="text/csv",
    )

with tab_over:
    st.subheader("Schema e tipi")
    schema_df = pl.DataFrame(
        {"colonna": df.columns, "tipo": [str(t) for t in df.dtypes]}
    )
    st.dataframe(schema_df, use_container_width=True)

    st.subheader("Valori nulli per colonna")
    nulls = df.null_count().transpose(include_header=True, column_names=["nulli"])
    st.dataframe(nulls, use_container_width=True)

    nums = numeric_cols(df)
    if nums:
        st.subheader("Statistiche descrittive (colonne numeriche)")
        st.dataframe(df.select(nums).describe(), use_container_width=True)

with tab_plot:
    st.subheader("Grafici")
    backend = st.radio("Backend", ["Plotly (interattivo)", "Matplotlib (statico)"], horizontal=True)
    kind = st.selectbox(
        "Tipo di grafico",
        ["Scatter", "Linea", "Barre", "Istogramma", "Box", "Heatmap correlazione"],
    )

    nums = numeric_cols(df)
    all_cols = df.columns

    if kind == "Heatmap correlazione":
        if len(nums) < 2:
            st.warning("Servono almeno 2 colonne numeriche.")
        else:
            chosen = st.multiselect("Colonne", nums, default=nums[: min(10, len(nums))])
            if len(chosen) >= 2:
                corr = df.select(chosen).to_pandas().corr()
                if backend.startswith("Plotly"):
                    fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
                    ax.set_xticks(range(len(chosen)), chosen, rotation=45, ha="right")
                    ax.set_yticks(range(len(chosen)), chosen)
                    fig.colorbar(im, ax=ax)
                    st.pyplot(fig)
    else:
        c1, c2 = st.columns(2)
        needs_y = kind in {"Scatter", "Linea", "Barre", "Box"}
        x = c1.selectbox("Asse X", all_cols)
        y = c2.selectbox("Asse Y", nums) if needs_y and nums else None
        color = st.selectbox("Colore (opzionale)", ["(nessuno)"] + all_cols)
        color = None if color == "(nessuno)" else color

        # Converto in pandas SOLO le colonne che servono al grafico.
        sub_cols = [c for c in {x, y, color} if c]
        pdf = df.select(sub_cols).to_pandas()

        if backend.startswith("Plotly"):
            fig = None
            if kind == "Scatter":
                fig = px.scatter(pdf, x=x, y=y, color=color)
            elif kind == "Linea":
                fig = px.line(pdf, x=x, y=y, color=color)
            elif kind == "Barre":
                fig = px.bar(pdf, x=x, y=y, color=color)
            elif kind == "Istogramma":
                fig = px.histogram(pdf, x=x, color=color)
            elif kind == "Box":
                fig = px.box(pdf, x=x, y=y, color=color)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 5))
            if kind == "Scatter":
                ax.scatter(pdf[x], pdf[y], s=12, alpha=0.6)
                ax.set_xlabel(x); ax.set_ylabel(y)
            elif kind == "Linea":
                ax.plot(pdf[x], pdf[y])
                ax.set_xlabel(x); ax.set_ylabel(y)
            elif kind == "Barre":
                ax.bar(pdf[x].astype(str), pdf[y])
                ax.set_xlabel(x); ax.set_ylabel(y)
                plt.xticks(rotation=45, ha="right")
            elif kind == "Istogramma":
                ax.hist(pdf[x].dropna(), bins=40)
                ax.set_xlabel(x); ax.set_ylabel("frequenza")
            elif kind == "Box":
                ax.boxplot(pdf[y].dropna())
                ax.set_ylabel(y)
            st.pyplot(fig)
