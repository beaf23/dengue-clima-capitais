#!/usr/bin/env python3
"""
script.py
Dengue (SINAN/DATASUS) x clima (INMET) nas 27 capitais.
Gera KPIs e uma página interativa estática em docs/.

Uso:
    python script.py                  # anos padrão: 2024 2025 2026
    python script.py --anos 2025      # um ano só, para testar
"""
import argparse
import ftplib
import html as hx
import io
import json
import os
import sys
import unicodedata
import zipfile
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dbfread import DBF
from epiweeks import Week

# ---------------------------------------------------------------------------
# Caminhos e fontes
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DOCS = ROOT / "docs"
DATA = DOCS / "data"
FIGS = DOCS / "figs"
POPULACAO_CSV = ROOT / "populacao_capitais.csv"

# SINAN: FTP do DATASUS. Pasta e código da dengue confirmados no pysus (DENG).
FTP_HOSTS = ["ftp.datasus.gov.br", "ftp.saude.gov.br"]
SINAN_DIRS = [
    "/dissemin/publicos/SINAN/DADOS/FINAIS",   # anos fechados
    "/dissemin/publicos/SINAN/DADOS/PRELIM",   # ano em andamento
]
# DT_NOTIFIC e SOROTIPO são opcionais: se faltarem, o script avisa e segue.
COLS_SINAN = ["ID_MN_RESI", "DT_SIN_PRI", "DT_NOTIFIC", "CLASSI_FIN", "SOROTIPO"]

# INMET: pacote anual de estações.
INMET_URL = "https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip"

# ---------------------------------------------------------------------------
# Parâmetros
# ---------------------------------------------------------------------------
# O arquivo do SINAN já traz só os casos prováveis (exceto descartados),
# conferido com a série oficial do Ministério (total 2024 = 6.564.924).
CLASSI_EXCLUIR = set()
RAIO_ESTACAO_KM = 60             # distância máxima entre capital e estação do INMET
SEMANAS_PROVISORIAS = 4          # últimas semanas sujeitas a atraso de notificação
MAX_LAG = 8                      # defasagem máxima (semanas) na correlação
MIN_HORAS_SEMANA = 0.7 * 168     # cobertura mínima horária para aceitar a média semanal
OFFSET_UF = {"AC": -5, "AM": -4, "MT": -4, "MS": -4, "RO": -4, "RR": -4}  # padrão: -3
ATRASO_MAX_DIAS = 120            # atrasos fora de 0 a 120 dias são tratados como erro

NOMES_VAR = {"chuva_mm": "Chuva", "temp_media_c": "Temperatura"}

SOROTIPOS = {1: "DENV-1", 2: "DENV-2", 3: "DENV-3", 4: "DENV-4"}
COLS_SOR = ["sor1", "sor2", "sor3", "sor4"]
COLS_CASOS = ["casos", "atr_sum", "atr_n"] + COLS_SOR

# Paleta: grafite, verde-menta, cinzas e areia clarinho
GRAFITE = "#1F2A36"
GRAFITE_CLARO = "#3B4B5E"
VERDE = "#3CC8A4"
VERDE_ESCURO = "#23846F"
VERDE_CLARO = "#BFEBDD"
CINZA = "#8A96A3"
CINZA_CLARO = "#D5DCE3"
AREIA = "#FBF8F2"

ACENTOS = [VERDE, GRAFITE, CINZA, VERDE_ESCURO, GRAFITE_CLARO,
           "#6FD9BF", CINZA_CLARO, "#2F3D4E", "#5FBFA6", "#A8B3BF", "#4F6175"]

CAPITAIS = pd.DataFrame([
    (1200401, "Rio Branco", "AC", -9.97, -67.81),
    (2704302, "Maceió", "AL", -9.67, -35.74),
    (1600303, "Macapá", "AP", 0.03, -51.07),
    (1302603, "Manaus", "AM", -3.12, -60.02),
    (2927408, "Salvador", "BA", -12.97, -38.50),
    (2304400, "Fortaleza", "CE", -3.73, -38.52),
    (5300108, "Brasília", "DF", -15.78, -47.93),
    (3205309, "Vitória", "ES", -20.32, -40.34),
    (5208707, "Goiânia", "GO", -16.68, -49.26),
    (2111300, "São Luís", "MA", -2.53, -44.30),
    (5103403, "Cuiabá", "MT", -15.60, -56.10),
    (5002704, "Campo Grande", "MS", -20.44, -54.65),
    (3106200, "Belo Horizonte", "MG", -19.92, -43.94),
    (1501402, "Belém", "PA", -1.46, -48.50),
    (2507507, "João Pessoa", "PB", -7.12, -34.86),
    (4106902, "Curitiba", "PR", -25.43, -49.27),
    (2611606, "Recife", "PE", -8.05, -34.88),
    (2211001, "Teresina", "PI", -5.09, -42.80),
    (3304557, "Rio de Janeiro", "RJ", -22.91, -43.17),
    (2408102, "Natal", "RN", -5.79, -35.21),
    (4314902, "Porto Alegre", "RS", -30.03, -51.23),
    (1100205, "Porto Velho", "RO", -8.76, -63.90),
    (1400100, "Boa Vista", "RR", 2.82, -60.67),
    (4205407, "Florianópolis", "SC", -27.60, -48.55),
    (3550308, "São Paulo", "SP", -23.55, -46.63),
    (2800308, "Aracaju", "SE", -10.91, -37.07),
    (1721000, "Palmas", "TO", -10.18, -48.33),
], columns=["ibge", "cidade", "uf", "lat", "lon"])
CAPITAIS["cod6"] = CAPITAIS["ibge"].astype(str).str[:6]

VAZIO_CASOS = pd.DataFrame(columns=["cod6", "ano_se", "se"] + COLS_CASOS)


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype=float) - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


@lru_cache(maxsize=None)
def semana_de(d):
    w = Week.fromdate(d)
    return w.year, w.week


def tem_53(a):
    try:
        return Week(a, 53).year == a
    except Exception:
        return False


def grade_semanas(anos):
    linhas = []
    for a in anos:
        n = 53 if tem_53(a) else 52
        for s in range(1, n + 1):
            linhas.append((a, s, Week(a, s).startdate()))
    return pd.DataFrame(linhas, columns=["ano_se", "se", "inicio_se"])


def mes_da_semana(inicio, ano_se):
    """Mês de uma semana epidemiológica: o mês em que cai a sua quarta-feira.
    Semanas que começam em dezembro e terminam em janeiro entram no mês correto do ano_se."""
    meio = pd.Timestamp(inicio) + pd.Timedelta(days=3)
    if meio.year == ano_se:
        return int(meio.month)
    return 1 if meio.year < ano_se else 12


def fmt(v, casas=0):
    """Número no padrão brasileiro: 1.234,5"""
    if v is None or pd.isna(v):
        return "—"
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def sinal(v):
    if v is None or pd.isna(v):
        return "—"
    return ("+" if v > 0 else "") + fmt(v, 1) + "%"


def forca(r):
    a = abs(r)
    return "muito fraca" if a < 0.1 else "fraca" if a < 0.3 else "moderada" if a < 0.5 else "forte"


# ---------------------------------------------------------------------------
# SINAN (casos): download do .dbc pelo FTP e conversão
# ---------------------------------------------------------------------------
def baixar_sinan_dbc(ano):
    """Retorna o caminho do .dbc, None se o arquivo não existe no servidor,
    ou levanta ConnectionError se nenhum host responder."""
    nome = f"DENGBR{str(ano)[-2:]}.dbc"
    destino = CACHE / nome
    if destino.exists() and destino.stat().st_size > 0:
        return destino

    CACHE.mkdir(parents=True, exist_ok=True)
    erros = []
    for host in FTP_HOSTS:
        try:
            ftp = ftplib.FTP(host, timeout=120)
        except (*ftplib.all_errors, OSError) as e:
            erros.append(f"{host}: {e}")
            continue
        with ftp:
            ftp.login()
            for pasta in SINAN_DIRS:
                try:
                    ftp.cwd(pasta)
                except ftplib.error_perm:
                    continue
                try:
                    nomes = [os.path.basename(n) for n in ftp.nlst()]
                except ftplib.error_perm:
                    nomes = []
                if nome in nomes:
                    log(f"  baixando {nome} de {host}{pasta}")
                    tmp = destino.with_suffix(".part")
                    with open(tmp, "wb") as f:
                        ftp.retrbinary(f"RETR {nome}", f.write)
                    tmp.replace(destino)
                    return destino
        # conectou, mas o arquivo não está nas pastas
        return None
    raise ConnectionError("; ".join(erros))


def dbc_para_dataframe(dbc):
    """Converte .dbc em DataFrame com os campos necessários."""
    import pyreaddbc

    dbf_path = dbc.with_suffix(".dbf")
    pyreaddbc.dbc2dbf(str(dbc), str(dbf_path))
    try:
        tabela = DBF(str(dbf_path), encoding="latin-1",
                     ignore_missing_memofile=True, load=False)
        presentes = set(getattr(tabela, "field_names", []) or [])
        faltando = [c for c in COLS_SINAN if presentes and c not in presentes]
        if faltando:
            log(f"  campos ausentes no DBF (serão tratados como vazios): {', '.join(faltando)}")
        registros = [{k: r.get(k) for k in COLS_SINAN} for r in tabela]
    finally:
        dbf_path.unlink(missing_ok=True)
    return pd.DataFrame(registros, columns=COLS_SINAN)


def normalizar_sinan(df):
    """Padroniza município, datas, classificação, atraso de notificação e sorotipo."""
    df = df.copy()
    df["cod6"] = df["ID_MN_RESI"].astype(str).str.strip().str[:6]
    # datas podem vir como date ou texto; to_datetime lida com os dois
    df["data"] = pd.to_datetime(df["DT_SIN_PRI"], errors="coerce", dayfirst=True, format="mixed")
    df["notif"] = pd.to_datetime(df["DT_NOTIFIC"], errors="coerce", dayfirst=True, format="mixed")
    df["classi"] = (pd.to_numeric(df["CLASSI_FIN"], errors="coerce")
                    .astype("Int64").astype(str))
    # atraso de notificação em dias (início dos sintomas -> notificação)
    atraso = (df["notif"] - df["data"]).dt.days
    df["atraso_ok"] = atraso.where(atraso.between(0, ATRASO_MAX_DIAS))
    # sorotipo: 1 a 4 viram colunas de contagem
    sor = pd.to_numeric(df["SOROTIPO"], errors="coerce")
    for k in SOROTIPOS:
        df[f"sor{k}"] = (sor == k).astype(int)
    return df.dropna(subset=["data"])


def agregar_sinan(df, ano):
    """Casos prováveis, atraso e sorotipos por capital e semana epidemiológica.
    Usa só as notificações cuja data de sintoma cai no ano do arquivo."""
    if df.empty:
        return VAZIO_CASOS.copy()
    df = normalizar_sinan(df)
    df = df[(df["data"].dt.year == ano)
            & (~df["classi"].isin(CLASSI_EXCLUIR))
            & (df["cod6"].isin(CAPITAIS["cod6"]))]
    if df.empty:
        return VAZIO_CASOS.copy()
    datas = df["data"].dt.date
    mapa = {d: Week.fromdate(d) for d in datas.unique()}
    df = df.assign(ano_se=[mapa[d].year for d in datas],
                   se=[mapa[d].week for d in datas])
    agg = df.groupby(["cod6", "ano_se", "se"]).agg(
        casos=("cod6", "size"),
        atr_sum=("atraso_ok", "sum"),
        atr_n=("atraso_ok", "count"),
        sor1=("sor1", "sum"), sor2=("sor2", "sum"),
        sor3=("sor3", "sum"), sor4=("sor4", "sum"),
    )
    return agg.reset_index()


def ler_sinan(ano):
    try:
        dbc = baixar_sinan_dbc(ano)
    except ConnectionError as e:
        log(f"  SINAN {ano}: sem conexão com o FTP ({e})")
        return VAZIO_CASOS.copy()
    if dbc is None:
        log(f"  SINAN {ano}: DENGBR{str(ano)[-2:]}.dbc não encontrado em FINAIS nem PRELIM")
        return VAZIO_CASOS.copy()
    log(f"  SINAN {ano}: convertendo {dbc.name}")
    bruto = dbc_para_dataframe(dbc)
    log(f"  {len(bruto):,} notificações lidas".replace(",", "."))
    return agregar_sinan(bruto, ano)


# ---------------------------------------------------------------------------
# INMET (clima)
# ---------------------------------------------------------------------------
def decodificar(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def num(v):
    try:
        return float(str(v).replace(",", "."))
    except ValueError:
        return np.nan


def ler_estacao(raw):
    linhas = decodificar(raw).splitlines()
    idx = next((i for i, l in enumerate(linhas[:60]) if norm(l).startswith("DATA;HORA")), None)
    if idx is None:
        return None, None
    meta = {}
    for l in linhas[:idx]:
        p = l.split(";")
        if len(p) < 2:
            continue
        k = norm(p[0]).rstrip(":").strip()
        v = p[1].strip()
        if k.startswith("CODIGO"):
            meta["codigo"] = v.upper()
        elif k.startswith("LATITUDE"):
            meta["lat"] = num(v)
        elif k.startswith("LONGITUDE"):
            meta["lon"] = num(v)
        elif k == "UF":
            meta["uf"] = v.upper()
    corpo = pd.read_csv(io.StringIO("\n".join(linhas[idx:])), sep=";", dtype=str, index_col=False)

    col = {}
    for c in corpo.columns:
        n = norm(c)
        if n.startswith("DATA") and "data" not in col:
            col["data"] = c
        elif n.startswith("HORA"):
            col["hora"] = c
        elif "PRECIP" in n:
            col["chuva"] = c
        elif "BULBO SECO" in n and "MAX" not in n and "MIN" not in n:
            col["temp"] = c
        elif "UMIDADE RELATIVA" in n and "MAX" not in n and "MIN" not in n:
            col["umid"] = c
    if not {"data", "hora", "temp"} <= col.keys():
        return meta, None

    dt = pd.to_datetime(corpo[col["data"]], format="mixed", dayfirst=True, errors="coerce")
    hr = corpo[col["hora"]].str.extract(r"(\d{1,2}):?(\d{2})")[0].astype(float)
    dt_utc = dt + pd.to_timedelta(hr, unit="h")
    offset = OFFSET_UF.get(meta.get("uf", ""), -3)
    # o carimbo marca o fim da hora medida; -30 min põe o registro no dia local correto
    dt_local = dt_utc - pd.Timedelta("30min") + pd.Timedelta(f"{offset}h")

    def medida(chave):
        s = pd.to_numeric(corpo[col[chave]].str.replace(",", ".", regex=False), errors="coerce")
        return s.mask(s == -9999)

    h = pd.DataFrame({
        "dt_local": dt_local,
        "chuva": medida("chuva") if "chuva" in col else np.nan,
        "temp": medida("temp"),
        "umid": medida("umid") if "umid" in col else np.nan,
    }).dropna(subset=["dt_local"])
    return meta, h


def semanal_estacao(h):
    dias = h["dt_local"].dt.date
    mapa = {d: semana_de(d) for d in dias.unique()}
    h = h.assign(ano_se=[mapa[d][0] for d in dias], se=[mapa[d][1] for d in dias])
    g = h.groupby(["ano_se", "se"])
    out = pd.DataFrame({
        "horas_temp": g["temp"].count(),
        "chuva_mm": g["chuva"].sum(min_count=1),
        "temp_media_c": g["temp"].mean(),
        "umid_media_pct": g["umid"].mean(),
    }).reset_index()
    ok = out["horas_temp"] >= MIN_HORAS_SEMANA
    out.loc[~ok, ["chuva_mm", "temp_media_c", "umid_media_pct"]] = np.nan
    return out


def ler_inmet(ano):
    url = INMET_URL.format(ano=ano)
    arq = CACHE / f"inmet_{ano}.zip"
    if not arq.exists():
        log(f"  baixando INMET {ano}")
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        arq.write_bytes(r.content)
    semanais, metas = [], []
    with zipfile.ZipFile(arq) as z:
        for nome in z.namelist():
            if not nome.lower().endswith(".csv"):
                continue
            meta, h = ler_estacao(z.read(nome))
            if not meta or h is None or "codigo" not in meta:
                continue
            sem = semanal_estacao(h)
            sem["codigo"] = meta["codigo"]
            semanais.append(sem)
            metas.append(meta)
    if not semanais:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(semanais, ignore_index=True), pd.DataFrame(metas)


def clima_por_capital(clima, metas):
    """Liga cada capital à estação mais próxima (dentro do raio) que tenha dados."""
    if clima.empty or metas.empty:
        return pd.DataFrame()
    metas = metas.dropna(subset=["lat", "lon"]).drop_duplicates("codigo", keep="last")
    saida = []
    for _, cap in CAPITAIS.iterrows():
        m = metas.assign(km=haversine(cap["lat"], cap["lon"], metas["lat"].values, metas["lon"].values))
        m = m[m["km"] <= RAIO_ESTACAO_KM].sort_values("km")
        for _, e in m.iterrows():
            sub = clima[clima["codigo"] == e["codigo"]]
            if not sub.empty:
                saida.append(sub.assign(cod6=cap["cod6"], estacao=e["codigo"],
                                        distancia_km=round(float(e["km"]), 1)))
                break
    return pd.concat(saida, ignore_index=True) if saida else pd.DataFrame()


# ---------------------------------------------------------------------------
# Base e KPIs
# ---------------------------------------------------------------------------
COLS_CLIMA = ["cod6", "ano_se", "se", "chuva_mm", "temp_media_c", "umid_media_pct",
              "estacao", "distancia_km"]


def carregar_populacao():
    if not POPULACAO_CSV.exists():
        log("  populacao_capitais.csv não encontrado: incidência não será calculada.")
        return None
    p = pd.read_csv(POPULACAO_CSV, dtype={"ibge": str})
    p["cod6"] = p["ibge"].str[:6]
    return p[["cod6", "populacao"]]


def montar_base(casos, clima, anos, pop, hoje):
    base = CAPITAIS[["cod6", "cidade", "uf"]].merge(grade_semanas(anos), how="cross")
    base = base.merge(casos, on=["cod6", "ano_se", "se"], how="left")
    for c in COLS_CASOS:
        if c not in base:
            base[c] = 0
    base[COLS_CASOS] = base[COLS_CASOS].fillna(0)
    base[["casos", "atr_n"] + COLS_SOR] = base[["casos", "atr_n"] + COLS_SOR].astype(int)
    if clima.empty:
        clima = pd.DataFrame(columns=COLS_CLIMA)
    base = base.merge(clima[COLS_CLIMA], on=["cod6", "ano_se", "se"], how="left")
    base["inicio_se"] = pd.to_datetime(base["inicio_se"])
    base = base[base["inicio_se"] <= pd.Timestamp(hoje)].copy()
    base["provisoria"] = base["inicio_se"] > pd.Timestamp(hoje) - pd.Timedelta(f"{7 * SEMANAS_PROVISORIAS}D")
    if pop is not None:
        base = base.merge(pop, on="cod6", how="left")
    else:
        base["populacao"] = np.nan
    base["incidencia_100k"] = base["casos"] / base["populacao"] * 1e5
    return base


def correlacoes(fech):
    res = []
    for cod, g in fech.sort_values("inicio_se").groupby("cod6"):
        for var in ["chuva_mm", "temp_media_c"]:
            if g[var].notna().sum() < 52:
                continue
            for k in range(MAX_LAG + 1):
                r = g["casos"].corr(g[var].shift(k), method="spearman")
                res.append((cod, var, k, r))
    df = pd.DataFrame(res, columns=["cod6", "variavel", "lag_semanas", "r"])
    if df.empty:
        return df
    return df.groupby(["variavel", "lag_semanas"], as_index=False)["r"].median()


def calcular(base, anos):
    fech = base[~base["provisoria"]]
    if fech.empty:
        sys.exit("Sem semanas fechadas para calcular os KPIs.")
    ref = fech["inicio_se"].max()
    r = fech[fech["inicio_se"] == ref].iloc[0]
    ano_ref, se_ref = int(r["ano_se"]), int(r["se"])

    nac = fech.groupby(["ano_se", "se"], as_index=False).agg(casos=("casos", "sum"))

    def caso(a, s):
        x = nac.loc[(nac["ano_se"] == a) & (nac["se"] == s), "casos"]
        return float(x.iloc[0]) if len(x) else None

    def var_pct(a, b):
        return round(100 * (a - b) / b, 1) if a is not None and b else None

    atual = caso(ano_ref, se_ref)
    ant = caso(ano_ref - 1, se_ref)
    hist = [(a, caso(a, se_ref)) for a in anos if a < ano_ref]
    hist = [(a, v) for a, v in hist if v is not None]
    media = float(np.mean([v for _, v in hist])) if hist else None
    anos_hist = ", ".join(str(a) for a, _ in hist)

    # acumulado no ano até a semana de referência, e o mesmo período do ano anterior
    acum = float(nac[(nac["ano_se"] == ano_ref) & (nac["se"] <= se_ref)]["casos"].sum())
    acum_ant = float(nac[(nac["ano_se"] == ano_ref - 1) & (nac["se"] <= se_ref)]["casos"].sum())

    # tendência: últimas 4 semanas contra as 4 anteriores
    serie = nac[(nac["ano_se"] == ano_ref) & (nac["se"] <= se_ref)].sort_values("se")["casos"].values
    if len(serie) >= 8 and serie[-8:-4].sum() > 0:
        tend = round(100 * (serie[-4:].sum() - serie[-8:-4].sum()) / serie[-8:-4].sum(), 1)
    else:
        tend = None

    # pico do ano até a semana de referência
    ano_nac = nac[nac["ano_se"] == ano_ref]
    if len(ano_nac):
        p = ano_nac.loc[ano_nac["casos"].idxmax()]
        pico_se, pico_val = int(p["se"]), float(p["casos"])
    else:
        pico_se, pico_val = None, None

    # sorotipo e atraso no ano de referência
    no_ano = fech[fech["ano_se"] == ano_ref]
    sor_tot = no_ano[COLS_SOR].sum()
    sor_n = float(sor_tot.sum())
    if sor_n > 0:
        k = int(sor_tot.idxmax()[-1])
        sor_valor = SOROTIPOS[k]
        sor_det = (f"{fmt(100 * sor_tot.max() / sor_n, 1)}% dos casos com sorotipo informado "
                   f"({fmt(sor_n)} casos)")
    else:
        sor_valor, sor_det = "—", "nenhum caso com sorotipo informado no ano"
    atr_s, atr_n = float(no_ano["atr_sum"].sum()), float(no_ano["atr_n"].sum())
    atr_valor = f"{fmt(atr_s / atr_n, 1)} dias" if atr_n > 0 else "—"
    atr_det = (f"média entre o início dos sintomas e a notificação, em {ano_ref} "
               f"({fmt(atr_n)} notificações com data válida)")

    janela = fech[fech["inicio_se"] > ref - pd.Timedelta("28D")]
    ult4 = janela.groupby(["cidade", "uf"], as_index=False).agg(
        casos_4s=("casos", "sum"), temp_4s=("temp_media_c", "mean"),
        chuva_4s=("chuva_mm", "sum"), populacao=("populacao", "first"))
    ult4["incidencia_4s_100k"] = ult4["casos_4s"] / ult4["populacao"] * 1e5
    pop_total = ult4["populacao"].sum(min_count=1)
    inc_nac = ult4["casos_4s"].sum() / pop_total * 1e5 if pd.notna(pop_total) and pop_total > 0 else None

    # média semanal por capital no ano de referência (para o mapa)
    med = (fech[fech["ano_se"] == ano_ref]
           .groupby(["cidade", "uf"], as_index=False)
           .agg(media_semanal=("casos", "mean"), total=("casos", "sum")))
    med = med.merge(CAPITAIS[["cidade", "lat", "lon"]], on="cidade", how="left")
    med = med.sort_values("media_semanal", ascending=False).reset_index(drop=True)

    cob = fech[fech["inicio_se"] == ref]["chuva_mm"].notna().mean()
    corr = correlacoes(fech)
    melhor = {}
    if not corr.empty:
        for var, g in corr.dropna().groupby("variavel"):
            i = g["r"].idxmax()
            melhor[var] = (int(g.loc[i, "lag_semanas"]), float(g.loc[i, "r"]))

    if melhor:
        defas_valor = " · ".join(f"{NOMES_VAR.get(v, v)}: {k} semanas antes" for v, (k, _) in melhor.items())
        defas_det = (" | ".join(f"{NOMES_VAR.get(v, v)}: r = {fmt(rv, 2)} ({forca(rv)})"
                                for v, (_, rv) in melhor.items())
                     + ". Associação estatística, não prova de causa.")
    else:
        defas_valor, defas_det = "—", "Dados insuficientes para calcular."

    if len(med):
        top = med.iloc[0]
        cap_valor = str(top["cidade"])
        cap_det = f"média de {fmt(top['media_semanal'], 1)} casos por semana em {ano_ref}"
    else:
        cap_valor, cap_det = "—", "sem dados"

    cards = [
        {"titulo": f"Casos na semana {se_ref}/{ano_ref}", "valor": fmt(atual),
         "detalhe": f"{sinal(var_pct(atual, ant))} em relação à mesma semana de {ano_ref - 1}",
         "destaque": True},
        {"titulo": f"Acumulado em {ano_ref}", "valor": fmt(acum),
         "detalhe": f"{sinal(var_pct(acum, acum_ant))} em relação ao mesmo período de {ano_ref - 1}"},
        {"titulo": "Tendência das últimas 4 semanas", "valor": sinal(tend),
         "detalhe": "comparado às 4 semanas anteriores (positivo = alta)"},
        {"titulo": "Pico do ano até agora",
         "valor": f"Semana {pico_se}" if pico_se else "—",
         "detalhe": f"{fmt(pico_val)} casos na semana de maior número" if pico_val else "sem dados"},
        {"titulo": "Variação vs. média histórica", "valor": sinal(var_pct(atual, media)),
         "detalhe": f"média da mesma semana em {anos_hist}" if anos_hist else "sem anos anteriores para comparar"},
        {"titulo": "Incidência nas capitais", "valor": fmt(inc_nac, 1),
         "detalhe": "casos por 100 mil habitantes, últimas 4 semanas"},
        {"titulo": "Clima (média das capitais)",
         "valor": f"{fmt(ult4['temp_4s'].mean(), 1)} °C · {fmt(ult4['chuva_4s'].mean())} mm",
         "detalhe": f"temperatura e chuva das últimas 4 semanas · cobertura do INMET: {fmt(cob * 100)}%"},
        {"titulo": "Capital com mais casos por semana", "valor": cap_valor, "detalhe": cap_det},
        {"titulo": "Sorotipo predominante", "valor": sor_valor, "detalhe": sor_det},
        {"titulo": "Atraso médio de notificação", "valor": atr_valor, "detalhe": atr_det},
        {"titulo": "Defasagem de maior associação", "valor": defas_valor,
         "detalhe": defas_det, "pequeno": True},
    ]

    sort_col = "incidencia_4s_100k" if ult4["populacao"].notna().any() else "casos_4s"
    top10 = ult4.sort_values(sort_col, ascending=False).head(10)
    return {"ano_ref": ano_ref, "se_ref": se_ref, "cards": cards, "nac": nac,
            "fech": fech, "top": top10, "corr": corr, "melhor": melhor, "mapa": med}


# ---------------------------------------------------------------------------
# Página interativa (Plotly no navegador; dados embutidos em JSON)
# ---------------------------------------------------------------------------
HTML_TEMPLATE = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dengue e clima nas capitais brasileiras</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{--texto:#1F2A36;--cinza:#5F6B7A;--fundo:#FBF8F2;--borda:#E4E0D6;--verde:#3CC8A4;--grafite:#1F2A36}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--fundo);color:var(--texto);margin:0;font-size:16px}
.wrap{max-width:1140px;margin:0 auto;padding:0 20px}
header{background:linear-gradient(135deg,#1F2A36 0%,#2F3D4E 60%,#23846F 100%);color:#fff;
  margin:0;padding:36px 40px 32px;box-shadow:0 4px 14px rgba(31,42,54,.25)}
header h1{font-size:2.05rem;margin:0 0 8px;font-weight:800}
header p{margin:0;color:#D5F5EA;font-size:1rem}
.explica{background:#fff;border:1px solid var(--borda);border-left:6px solid var(--verde);
  border-radius:10px;padding:14px 18px;margin:24px 0 6px;line-height:1.6}
.explica b{color:var(--grafite)}
.nota-cards{color:var(--cinza);font-size:.9rem;margin:14px 0 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:10px 0 6px}
.card{background:#fff;border:1px solid var(--borda);border-top:5px solid var(--acc,#3CC8A4);
  border-radius:12px;padding:16px 18px;box-shadow:0 2px 6px rgba(31,42,54,.07)}
.card.destaque{background:linear-gradient(135deg,#23846F,#3CC8A4);border-color:#23846F;color:#fff}
.rotulo{display:block;font-size:.78rem;font-weight:800;text-transform:uppercase;letter-spacing:.05em;color:var(--acc,#23846F)}
.card.destaque .rotulo{color:#E9FBF5}
.card strong{display:block;font-size:1.75rem;margin:8px 0 6px;color:var(--texto)}
.card.destaque strong{color:#fff}
.card.pequeno strong{font-size:1.02rem;line-height:1.45;font-weight:700}
.card small{display:block;color:var(--cinza);font-size:.88rem;line-height:1.4}
.card.destaque small{color:#E9FBF5}
.controles{display:flex;flex-wrap:wrap;gap:14px 24px;align-items:flex-end;background:#F1EEE6;
  border:1px solid #DDD7C8;border-radius:12px;padding:14px 18px;margin-top:18px;
  position:sticky;top:0;z-index:20;box-shadow:0 3px 10px rgba(31,42,54,.10)}
.controles label{font-size:.82rem;font-weight:700;color:var(--cinza);display:flex;flex-direction:column;gap:5px;min-width:170px}
.controles select{padding:7px 8px;border:1px solid #C9C3B3;border-radius:6px;font-size:.95rem;background:#fff;color:var(--texto)}
.controles select:focus{outline:2px solid #3CC8A4;outline-offset:1px}
.controles input[type=range]{accent-color:#23846F;width:210px}
.controles .valor{font-weight:800;color:#23846F}
.controles button{background:linear-gradient(135deg,#23846F,#3CC8A4);color:#fff;border:0;border-radius:8px;
  padding:9px 14px;font-weight:700;cursor:pointer}
.resumo{font-size:.95rem;color:#23846F;font-weight:700;margin:12px 2px 0}
.migalha{display:none;align-items:center;gap:12px;flex-wrap:wrap;background:#E3F6EF;color:#1F2A36;
  font-weight:700;font-size:.95rem;padding:9px 14px;border-radius:8px;margin-top:10px}
.migalha.on{display:flex}
.migalha button{background:#fff;color:#23846F;border:1px solid #9ADBC8;border-radius:6px;padding:5px 10px;
  font-weight:700;cursor:pointer}
section{background:#fff;border:1px solid var(--borda);border-radius:12px;padding:18px 20px;margin-top:18px;
  box-shadow:0 2px 6px rgba(31,42,54,.05)}
section h2{font-size:1.2rem;margin:0 0 4px;padding-left:12px;border-left:5px solid var(--sec,#3CC8A4)}
section p.sub{color:var(--cinza);margin:6px 0 10px;font-size:.95rem;line-height:1.55}
.meio{color:#23846F;font-weight:700;font-size:.95rem;margin:8px 0 0}
.periodo-tab{display:inline-block;background:#E3F6EF;color:#1F2A36;font-weight:700;font-size:.92rem;padding:6px 12px;border-radius:8px;margin:4px 0 10px}
.grafico{width:100%;height:420px}
.mapa{width:100%;height:480px}
.vazio{color:var(--cinza);padding:24px;text-align:center;background:var(--fundo);border-radius:8px}
.duas{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media (max-width:900px){.duas{grid-template-columns:1fr}}
.s1{--sec:#3CC8A4}.s2{--sec:#23846F}.s3{--sec:#8A96A3}.s4{--sec:#1F2A36}.s5{--sec:#3B4B5E}.s6{--sec:#23846F}.s7{--sec:#8A96A3}
.tabela-wrap{max-height:460px;overflow:auto;border-radius:8px;border:1px solid var(--borda)}
table{width:100%;border-collapse:collapse;font-size:.92rem}
th{background:#1F2A36;color:#fff;text-align:left;padding:9px 10px;position:sticky;top:0;z-index:1}
td{padding:8px 10px;border-bottom:1px solid #EEEAE0}
tbody tr{cursor:pointer}
tbody tr:hover td{filter:brightness(.97)}
tr.sel td{outline:2px solid #3CC8A4;outline-offset:-2px}
.rodape{margin-top:32px;background:linear-gradient(180deg,#1F2A36,#2F3D4E);color:#E9EEF3}
.rodape .wrap{padding:30px 20px 24px}
.rodape h2{color:#fff;font-size:1.2rem;margin:0 0 10px;padding-left:12px;border-left:5px solid #3CC8A4}
.metodo{padding-left:20px;margin:6px 0}
.metodo li{margin-bottom:9px;line-height:1.55;color:#D5DCE3}
.rodape footer{color:#8A96A3;font-size:.88rem;margin-top:18px;border-top:1px solid #3B4B5E;padding-top:14px}
@media (max-width:600px){header{padding:28px 20px}.grafico{height:340px}.mapa{height:380px}}
</style></head>
<body>
<header>
  <div class="wrap" style="padding:0">
    <h1>Dengue e clima nas capitais brasileiras</h1>
    <p>Atualizado em __ATUALIZADO__ (UTC) · Semana de referência: __SEMANA__</p>
  </div>
</header>

<div class="wrap">
<div class="explica">
  <b>Como ler este painel.</b> Os dados aparecem por <b>mês</b>. Cada semana epidemiológica é contada no mês em que cai a sua quarta-feira.
  Clique em um mês em qualquer gráfico para ver as semanas dele, e use o botão que aparece acima dos gráficos para voltar.
  O seletor <b>Visualizar por</b> alterna entre meses e semanas.
  <b>Casos</b> são os casos prováveis de dengue. <b>Incidência</b> é o número de casos por 100 mil habitantes.
  <b>Defasagem</b> mostra quantas semanas antes o clima melhor acompanha os casos. É uma associação, não prova de causa.
</div>

<p class="nota-cards">Os cartões mostram sempre a semana de referência (semana __SEMANA__). Gráficos, mapa e tabela respondem aos filtros.</p>
<div class="cards">__CARDS__</div>

<div class="controles">
  <label>Ano
    <select id="ano"></select>
  </label>
  <label>Visualizar por
    <select id="gran">
      <option value="mes">Mês</option>
      <option value="semana">Semana</option>
    </select>
  </label>
  <label><span id="iniRot">Mês inicial</span> <span class="valor" id="iniL"></span>
    <input type="range" id="ini" min="1" max="12" value="1">
  </label>
  <label><span id="fimRot">Mês final</span> <span class="valor" id="fimL"></span>
    <input type="range" id="fim" min="1" max="12" value="12">
  </label>
  <label>Capital
    <select id="cap"></select>
  </label>
  <label>Ranking por
    <select id="metrica">
      <option value="inc">Incidência por 100 mil</option>
      <option value="casos">Casos</option>
    </select>
  </label>
  <button id="reset" type="button">Limpar filtros</button>
</div>
<p class="resumo" id="resumo"></p>
<div class="migalha" id="migalha"></div>

<section class="s1">
  <h2>Casos por mês</h2>
  <p class="sub">Total de casos por mês em cada ano. A faixa verde marca o período filtrado. Clique em um mês para ver as semanas dele.</p>
  <div id="curva" class="grafico"></div>
</section>

<section class="s6">
  <h2>Percentual de casos por ano</h2>
  <p class="sub">Parte do total do ano que já tinha ocorrido até cada mês. Assim dá para comparar em que época do ano cada ano concentrou os casos. Ao passar o mouse, aparece também a incidência acumulada por 100 mil habitantes. Para o ano em andamento, o total é o acumulado até a última semana fechada.</p>
  <div id="percent" class="grafico"></div>
  <p class="meio" id="meio"></p>
</section>

<div class="duas">
<section class="s2">
  <h2>Mapa: incidência por capital</h2>
  <p class="sub">Cor clara para menor incidência e escura para maior. O tamanho da bolha indica o total de casos. Clique em uma capital para selecioná-la.</p>
  <div id="mapa" class="mapa"></div>
</section>

<section class="s3">
  <h2>Ranking das capitais</h2>
  <p class="sub">Ordenado pela métrica escolhida no filtro. Do verde claro (menor valor) ao grafite (maior valor). Clique em uma barra para selecionar a capital.</p>
  <div id="ranking" style="width:100%;height:480px"></div>
</section>
</div>

<section class="s7">
  <h2>Sorotipos por mês</h2>
  <p class="sub">Casos com sorotipo informado, empilhados por tipo (DENV-1 a DENV-4), no período filtrado. Clique em um mês para ver as semanas dele.</p>
  <div id="sorotipo" class="grafico"></div>
</section>

<section class="s4">
  <h2>Incidência, chuva e atraso por capital</h2>
  <p class="sub">Incidência por 100 mil habitantes, chuva média semanal (INMET) e atraso médio de notificação. Clique em uma linha para selecionar a capital.</p>
  <p class="periodo-tab" id="periodoTab"></p>
  <div class="tabela-wrap">
    <table>
      <thead><tr><th>Capital</th><th>UF</th><th>Incidência por 100 mil</th><th>Casos no período</th><th>Chuva média (mm por semana)</th><th>Atraso médio (dias)</th></tr></thead>
      <tbody id="corpo"></tbody>
    </table>
  </div>
</section>

<section class="s5">
  <h2>Clima e casos: defasagem de maior associação</h2>
  <p class="sub"><b>Como ler:</b> r vai de -1 a 1 e mede o quanto duas séries acompanham uma à outra. Abaixo de 0,1 é muito fraca; de 0,1 a 0,3, fraca; de 0,3 a 0,5, moderada; acima de 0,5, forte. A defasagem é medida em semanas, porque indica um atraso de dias ou semanas entre clima e casos.</p>
  <div id="defasagem" class="grafico"></div>
</section>
</div>

<div class="rodape">
<div class="wrap">
  <h2>Metodologia</h2>
  <ul class="metodo">__METODO__</ul>
  <footer>Dados: SINAN/DATASUS (casos), INMET (clima) e IBGE (população). Código aberto no repositório.</footer>
</div>
</div>

<script>
const D = __DADOS__;
const MESES = ['Jan','Fev','Mar','Abr','Mai','Jun','Jul','Ago','Set','Out','Nov','Dez'];
const MESES_L = ['Janeiro','Fevereiro','Março','Abril','Maio','Junho','Julho','Agosto','Setembro','Outubro','Novembro','Dezembro'];

// Paleta: grafite, verde-menta, cinzas e areia clarinho
const GRAFITE = '#1F2A36', GRAFITE_CLARO = '#3B4B5E', VERDE = '#3CC8A4', VERDE_ESCURO = '#23846F',
      VERDE_CLARO = '#BFEBDD', CINZA = '#8A96A3', CINZA_CLARO = '#D5DCE3', AREIA = '#FBF8F2';
const COR_REF = VERDE_ESCURO;
const PAL_ANOS = [VERDE, GRAFITE, CINZA, VERDE_ESCURO, GRAFITE_CLARO, '#6FD9BF'];

// Sorotipos: escala suave de verde-água claro a cinza-azulado (DENV-1 a DENV-4)
const SORCOR = ['#9FD9C7', '#5FB9A0', '#7E96AD', '#4E6379'];
const COR_DEF = [VERDE_ESCURO, GRAFITE, CINZA, VERDE];

// Escalas: do areia ao grafite (incidência, mapa e tabela) e do verde claro ao grafite (ranking)
const ESC = [[0,'#FBF8F2'],[0.25,'#D5F2E8'],[0.5,'#7FD9C2'],[0.75,'#2FA88A'],[1,'#1F2A36']];
const ESC_BARRAS = [[0,'#BFEBDD'],[0.35,'#6FD9BF'],[0.7,'#23846F'],[1,'#1F2A36']];
const ESC_MAPA = [[0,'#FBF8F2'],[0.25,'#D5F2E8'],[0.5,'#7FD9C2'],[0.75,'#2FA88A'],[1,'#1F2A36']];

const BASE = {
  margin:{t:30,r:20,b:60,l:60}, paper_bgcolor:'#fff', plot_bgcolor:'#fff',
  font:{family:'system-ui, sans-serif', size:14, color:'#1F2A36'},
  hovermode:'closest', legend:{orientation:'h', y:-0.2}
};
const CFG = {responsive:true, displaylogo:false, modeBarButtonsToRemove:['lasso2d','select2d']};

// gran: 'mes' ou 'semana'. drill: mês aberto (1-12) quando o usuário clicou em um mês.
const S = {ano:D.ano_ref, gran:'mes', ini:1, fim:D.maxse[String(D.ano_ref)], drill:null, cid:null, metrica:'inc'};
let ORDEM_RANK = [];

// Índice semana -> mês, por ano (a partir de D.rows)
const MES_SEM = {};
D.rows.forEach(r => {
  if (!MES_SEM[r[1]]) MES_SEM[r[1]] = {};
  MES_SEM[r[1]][r[2]] = r[12];
});

// Índices das colunas em D.rows:
// 0 capital, 1 ano, 2 semana, 3 casos, 4 chuva, 5 temperatura, 6 soma do atraso,
// 7 notificações com atraso, 8-11 sorotipos 1 a 4, 12 mês

function rgbDe(h){ return [1,3,5].map(i => parseInt(h.substr(i,2),16)); }
function corEscala(t, esc){
  esc = esc || ESC;
  t = Math.max(0, Math.min(1, t || 0));
  for (let i = 1; i < esc.length; i++) {
    if (t <= esc[i][0]) {
      const [t0,c0] = esc[i-1], [t1,c1] = esc[i];
      const f = (t - t0) / ((t1 - t0) || 1), a = rgbDe(c0), b = rgbDe(c1);
      return 'rgb(' + a.map((v,j) => Math.round(v + (b[j]-v)*f)).join(',') + ')';
    }
  }
  return esc[esc.length-1][1];
}
function fmtBR(v, c=0){
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return v.toLocaleString('pt-BR', {minimumFractionDigits:c, maximumFractionDigits:c});
}

// Mês de uma semana (null se a semana não existe no ano)
function mesDeSemana(a, s){
  return (MES_SEM[a] && MES_SEM[a][s]) || null;
}
function maxMesAno(a){
  const m = MES_SEM[a] || {};
  const vals = Object.values(m);
  return vals.length ? Math.max(...vals) : 12;
}
// Primeira e última semana de um mês no ano
function semanasDoMes(a, m){
  const m2 = MES_SEM[a] || {};
  const ws = Object.keys(m2).map(Number).filter(w => m2[w] === m);
  return ws.length ? [Math.min(...ws), Math.max(...ws)] : null;
}
// Meses que têm alguma semana no intervalo de semanas filtrado
function mesesNoPeriodo(a){
  const s = new Set();
  for (let w = S.ini; w <= S.fim; w++) {
    const m = mesDeSemana(a, w);
    if (m) s.add(m);
  }
  return [...s];
}

// Soma de casos de um ano por mês e por semana (ano inteiro, respeita capital)
function serieAno(a){
  const porMes = Array(12).fill(0), porSem = {}; let maxM = 0;
  D.rows.forEach(r => {
    if (r[1] !== a || (S.cid !== null && r[0] !== S.cid)) return;
    porMes[r[12]-1] += r[3];
    porSem[r[2]] = (porSem[r[2]] || 0) + r[3];
    if (r[12] > maxM) maxM = r[12];
  });
  return {porMes, porSem, maxM};
}

// Agrega por capital no período filtrado (semanas S.ini..S.fim)
function porCapital(){
  const P = D.caps.map((c,i) => ({i, n:c.n, u:c.u, la:c.la, lo:c.lo, p:c.p,
                                  casos:0, chS:0, chN:0, atS:0, atN:0}));
  D.rows.forEach(r => {
    if (r[1] !== S.ano || r[2] < S.ini || r[2] > S.fim) return;
    const x = P[r[0]];
    x.casos += r[3];
    if (r[4] !== null) { x.chS += r[4]; x.chN += 1; }
    x.atS += r[6]; x.atN += r[7];
  });
  P.forEach(x => {
    x.inc = x.p ? x.casos / x.p * 1e5 : null;
    x.chuva = x.chN ? x.chS / x.chN : null;
    x.atraso = x.atN ? x.atS / x.atN : null;
  });
  return P;
}

function rotuloPeriodo(){
  if (S.drill !== null) return MESES_L[S.drill-1] + ' de ' + S.ano;
  if (S.gran === 'mes') {
    const mi = mesDeSemana(S.ano, S.ini), mf = mesDeSemana(S.ano, S.fim);
    if (mi && mf) return (mi === mf ? MESES_L[mi-1] : MESES_L[mi-1] + ' a ' + MESES_L[mf-1]) + ' de ' + S.ano;
  }
  return `semanas ${S.ini} a ${S.fim} de ${S.ano}`;
}

function resumo(P){
  const tot = P.reduce((a,x) => a + x.casos, 0);
  const alvo = S.cid === null ? 'todas as 27 capitais' : D.caps[S.cid].n;
  document.getElementById('resumo').textContent =
    `Período: ${rotuloPeriodo()} · ${alvo} · ${fmtBR(tot)} casos`;
}

function rotuloX(v){ return S.gran === 'mes' ? MESES_L[v-1] : 'Semana ' + v; }

function eixoX(extra){
  let base;
  if (S.gran === 'mes') {
    base = {title:'Mês', tickmode:'array', tickvals:Array.from({length:12},(_,i)=>i+1), ticktext:MESES,
            range:[0.5,12.5], gridcolor:'#EEEAE0'};
  } else if (S.drill !== null) {
    base = {title:'Semana epidemiológica', dtick:1, range:[S.ini-0.5, S.fim+0.5], gridcolor:'#EEEAE0'};
  } else {
    base = {title:'Semana epidemiológica', dtick:4, range:[0.5,53.5], gridcolor:'#EEEAE0'};
  }
  return Object.assign(base, extra || {});
}

function renderCurva(){
  const traces = D.anos.map((a,k) => {
    const s = serieAno(a), ref = a === S.ano;
    let x, y;
    if (S.gran === 'mes') {
      x = Array.from({length:s.maxM}, (_,i) => i+1);
      y = s.porMes.slice(0, s.maxM);
    } else {
      x = Object.keys(s.porSem).map(Number).sort((p,q) => p-q);
      y = x.map(w => s.porSem[w]);
    }
    return {type:'scatter', mode:'lines+markers', name:String(a), x, y,
      customdata: x.map(rotuloX),
      marker:{size: ref ? 7 : 5},
      line:{width: ref ? 4 : 2.2, color: ref ? COR_REF : PAL_ANOS[k % PAL_ANOS.length], dash: ref ? 'solid' : 'dot'},
      hovertemplate:'%{customdata}: <b>%{y:,}</b> casos<extra>' + a + '</extra>'};
  });

  let shapes = [];
  if (S.gran === 'mes') {
    const m = mesesNoPeriodo(S.ano);
    if (m.length) shapes = [{type:'rect', xref:'x', yref:'paper', x0:Math.min(...m)-0.5, x1:Math.max(...m)+0.5,
                             y0:0, y1:1, fillcolor:'rgba(60,200,164,0.14)', line:{width:0}}];
  } else if (S.drill === null) {
    shapes = [{type:'rect', xref:'x', yref:'paper', x0:S.ini-0.5, x1:S.fim+0.5, y0:0, y1:1,
               fillcolor:'rgba(60,200,164,0.14)', line:{width:0}}];
  }

  Plotly.react('curva', traces, Object.assign({}, BASE, {
    xaxis: eixoX(),
    yaxis:{title: S.cid === null ? 'Casos nas capitais' : 'Casos em ' + D.caps[S.cid].n,
           gridcolor:'#EEEAE0', separatethousands:true},
    shapes
  }), CFG);
}

function renderPercent(){
  const pop = S.cid === null ? D.pop_total : (D.caps[S.cid].p || null);
  const traces = [], meio = [];
  D.anos.forEach((a,k) => {
    const s = serieAno(a);
    let x, vals;
    if (S.gran === 'mes') {
      x = Array.from({length:s.maxM}, (_,i) => i+1);
      vals = s.porMes.slice(0, s.maxM);
    } else {
      x = Object.keys(s.porSem).map(Number).sort((p,q) => p-q);
      vals = x.map(w => s.porSem[w]);
    }
    const tot = vals.reduce((p,q) => p+q, 0);
    let cum = 0, metade = null;
    const pct = [], inc = [], lab = [];
    x.forEach((v,i) => {
      cum += vals[i];
      const p = tot ? 100 * cum / tot : 0;
      pct.push(p);
      inc.push(pop ? cum / pop * 1e5 : 0);
      lab.push(rotuloX(v));
      if (metade === null && p >= 50) metade = v;
    });
    const ref = a === S.ano;
    traces.push({type:'scatter', mode:'lines+markers', name:String(a), x, y:pct,
      customdata: x.map((v,i) => [lab[i], inc[i]]),
      marker:{size: ref ? 7 : 5},
      line:{width: ref ? 4 : 2.2, color: ref ? COR_REF : PAL_ANOS[k % PAL_ANOS.length], dash: ref ? 'solid' : 'dot'},
      hovertemplate:'%{customdata[0]}: <b>%{y:.1f}%</b> dos casos do ano<br>' +
        'Incidência acumulada: %{customdata[1]:.1f} por 100 mil<extra>' + a + '</extra>'});
    meio.push(a + ': ' + (metade === null ? '—' : (S.gran === 'mes' ? MESES_L[metade-1] : 'semana ' + metade)));
  });
  const limite = S.gran === 'mes' ? [0.5, 12.5] : [0.5, 53.5];
  traces.push({type:'scatter', mode:'lines', x:limite, y:[50,50], name:'50%',
    line:{color:CINZA, dash:'dash', width:1}, hoverinfo:'skip', showlegend:false});
  Plotly.react('percent', traces, Object.assign({}, BASE, {
    xaxis: eixoX(),
    yaxis:{title:'% dos casos do ano já ocorridos', range:[0,105], ticksuffix:'%', gridcolor:'#EEEAE0'}
  }), CFG);
  document.getElementById('meio').textContent =
    'Momento em que cada ano atingiu 50% dos casos: ' + meio.join(' · ');
}

function renderSorotipo(){
  const soma = {};
  D.rows.forEach(r => {
    if (r[1] !== S.ano || r[2] < S.ini || r[2] > S.fim) return;
    if (S.cid !== null && r[0] !== S.cid) return;
    const key = S.gran === 'mes' ? r[12] : r[2];
    if (!soma[key]) soma[key] = [0,0,0,0];
    for (let k = 0; k < 4; k++) soma[key][k] += r[8+k];
  });
  let xs;
  if (S.gran === 'mes') {
    const s = serieAno(S.ano);
    xs = Array.from({length:s.maxM}, (_,i) => i+1);
  } else {
    xs = [];
    for (let w = S.ini; w <= S.fim; w++) xs.push(w);
  }
  const traces = [0,1,2,3].map(k => ({type:'bar', name:'DENV-' + (k+1), x:xs,
    y:xs.map(v => soma[v] ? soma[v][k] : 0),
    marker:{color:SORCOR[k], line:{color:'#FFFFFF', width:0.6}},
    customdata: xs.map(rotuloX),
    hovertemplate:'%{customdata}: <b>%{y:,}</b> casos<extra>DENV-' + (k+1) + '</extra>'}));
  Plotly.react('sorotipo', traces, Object.assign({}, BASE, {
    barmode:'stack',
    xaxis: eixoX(),
    yaxis:{title:'Casos com sorotipo informado', gridcolor:'#EEEAE0', separatethousands:true}
  }), CFG);
}

function renderMapa(P){
  const com = P.filter(x => x.inc !== null);
  const maxI = Math.max(1, ...com.map(x => x.inc));
  const maxC = Math.max(1, ...P.map(x => x.casos));
  Plotly.react('mapa', [{type:'scattergeo', mode:'markers',
    lat:P.map(x => x.la), lon:P.map(x => x.lo),
    marker:{size:P.map(x => 10 + 30 * Math.sqrt(x.casos / maxC)),
      color:P.map(x => x.inc ?? 0), colorscale:ESC_MAPA, cmin:0, cmax:maxI,
      colorbar:{title:{text:'Incidência<br>por 100 mil'}, thickness:14, len:0.6},
      line:{width:P.map(x => S.cid === x.i ? 4 : 1),
            color:P.map(x => S.cid === x.i ? '#1F2A36' : '#5F6B7A')}, opacity:0.95},
    customdata:P.map(x => [x.n, fmtBR(x.inc,1), fmtBR(x.casos), x.i, fmtBR(x.chuva,1)]),
    hovertemplate:'<b>%{customdata[0]}</b><br>Incidência: %{customdata[1]} por 100 mil' +
      '<br>Casos no período: %{customdata[2]}<br>Chuva média: %{customdata[4]} mm/semana<extra></extra>'
  }], {
    geo:{scope:'south america', lonaxis:{range:[-75,-33]}, lataxis:{range:[-35,6]},
      showland:true, landcolor:'#F4F1E9', showocean:true, oceancolor:'#DCE8EE',
      showcountries:true, countrycolor:'#8A96A3', showsubunits:true, subunitcolor:'#CFD6DE'},
    margin:{t:10,b:10,l:0,r:0}, paper_bgcolor:'#fff'
  }, CFG);
}

function renderRanking(P){
  const porInc = S.metrica === 'inc';
  const itens = P.filter(x => !porInc || x.inc !== null)
                 .sort((a,b) => porInc ? b.inc - a.inc : b.casos - a.casos);
  ORDEM_RANK = itens.map(x => x.i);
  const vals = itens.map(x => porInc ? x.inc : x.casos);
  const max = Math.max(1, ...vals);
  Plotly.react('ranking', [{type:'bar', orientation:'h', y:itens.map(x => x.n), x:vals,
    marker:{color:vals.map(v => corEscala(v / max, ESC_BARRAS)), line:{color:'#1F2A36', width:0.5}},
    hovertemplate:'%{y}: <b>%{x:,.1f}</b><extra></extra>'}],
    Object.assign({}, BASE, {margin:{t:20,r:20,b:50,l:150}, showlegend:false,
      yaxis:{autorange:'reversed'},
      xaxis:{title: porInc ? 'Casos por 100 mil habitantes' : 'Casos', gridcolor:'#EEEAE0'}}),
    CFG);
}

function renderTabela(P){
  const ini = S.ini, fim = S.fim, n = fim - ini + 1;
  const alvo = S.cid === null ? '' : ' · ' + D.caps[S.cid].n;
  document.getElementById('periodoTab').textContent =
    `Período: ${rotuloPeriodo()}${alvo} (${n} semana${n === 1 ? '' : 's'})`;

  const max = Math.max(1, ...P.map(x => x.inc ?? 0));
  const linhas = P.slice()
    .sort((a,b) => (b.inc ?? -1) - (a.inc ?? -1))
    .map(x => {
      const t = (x.inc ?? 0) / max;
      const cor = corEscala(t), tc = t > 0.55 ? '#fff' : '#1F2A36';
      return `<tr data-i="${x.i}" class="${S.cid === x.i ? 'sel' : ''}">` +
        `<td>${x.n}</td><td>${x.u}</td>` +
        `<td style="background:${cor};color:${tc};font-weight:700">${fmtBR(x.inc,1)}</td>` +
        `<td>${fmtBR(x.casos)}</td><td>${fmtBR(x.chuva,1)}</td><td>${fmtBR(x.atraso,1)}</td></tr>`;
    }).join('');
  document.getElementById('corpo').innerHTML = linhas;
}

function voltarParaMeses(){
  S.gran = 'mes'; S.drill = null; S.ini = 1; S.fim = D.maxse[String(S.ano)];
  sincronizar();
}

function renderMigalha(){
  const el = document.getElementById('migalha');
  if (S.drill !== null) {
    el.classList.add('on');
    el.innerHTML = `<span>Ano ${S.ano} › ${MESES_L[S.drill-1]} › semanas ${S.ini} a ${S.fim}</span>` +
                   `<button id="voltarMes" type="button">← voltar para meses</button>`;
    document.getElementById('voltarMes').onclick = voltarParaMeses;
  } else {
    el.classList.remove('on');
    el.innerHTML = '';
  }
}

function atualizar(){
  const P = porCapital();
  resumo(P);
  renderMigalha();
  renderCurva();
  renderPercent();
  renderMapa(P);
  renderRanking(P);
  renderSorotipo();
  renderTabela(P);
}

function sincronizar(){
  const maxS = D.maxse[String(S.ano)];
  const maxM = maxMesAno(S.ano);
  if (S.fim > maxS) S.fim = maxS;
  if (S.ini < 1) S.ini = 1;
  if (S.ini > S.fim) S.ini = S.fim;

  const ini = document.getElementById('ini'), fim = document.getElementById('fim');
  if (S.gran === 'mes') {
    const mi = mesDeSemana(S.ano, S.ini) || 1;
    const mf = mesDeSemana(S.ano, S.fim) || maxM;
    ini.max = maxM; fim.max = maxM;
    ini.value = mi; fim.value = mf;
    document.getElementById('iniRot').textContent = 'Mês inicial';
    document.getElementById('fimRot').textContent = 'Mês final';
    document.getElementById('iniL').textContent = MESES_L[mi-1];
    document.getElementById('fimL').textContent = MESES_L[mf-1];
  } else {
    ini.max = maxS; fim.max = maxS;
    ini.value = S.ini; fim.value = S.fim;
    document.getElementById('iniRot').textContent = 'Semana inicial';
    document.getElementById('fimRot').textContent = 'Semana final';
    document.getElementById('iniL').textContent = 'Semana ' + S.ini;
    document.getElementById('fimL').textContent = 'Semana ' + S.fim;
  }
  document.getElementById('ano').value = S.ano;
  document.getElementById('gran').value = S.gran;
  document.getElementById('cap').value = S.cid === null ? '' : String(S.cid);
  document.getElementById('metrica').value = S.metrica;
  atualizar();
}

// Define o período por meses (mes inicial e mes final, inclusive)
function setMeses(mi, mf){
  const a = semanasDoMes(S.ano, mi), b = semanasDoMes(S.ano, mf);
  if (a && b) { S.ini = a[0]; S.fim = b[1]; }
  S.gran = 'mes'; S.drill = null;
}

// Drill down: abre as semanas de um mês
function detalharMes(a, m){
  const r = semanasDoMes(a, m);
  if (!r) return;
  S.ano = a; S.gran = 'semana'; S.drill = m; S.ini = r[0]; S.fim = r[1];
  sincronizar();
}

function selecionarCidade(i){
  S.cid = (S.cid === i) ? null : i;
  sincronizar();
}

function iniciarControles(){
  const sa = document.getElementById('ano');
  D.anos.forEach(a => sa.add(new Option(a, a)));
  const sc = document.getElementById('cap');
  sc.add(new Option('Todas as capitais', ''));
  D.caps.forEach((c,i) => sc.add(new Option(c.n + ' (' + c.u + ')', i)));

  sa.onchange = () => {
    S.ano = Number(sa.value); S.ini = 1; S.fim = D.maxse[String(S.ano)]; S.drill = null;
    sincronizar();
  };
  document.getElementById('gran').onchange = e => {
    S.gran = e.target.value; S.drill = null; S.ini = 1; S.fim = D.maxse[String(S.ano)];
    sincronizar();
  };
  document.getElementById('ini').oninput = e => {
    const v = Number(e.target.value);
    if (S.gran === 'mes') {
      const mf = mesDeSemana(S.ano, S.fim) || maxMesAno(S.ano);
      setMeses(v, Math.max(v, mf));
    } else {
      S.ini = v; S.drill = null; if (S.ini > S.fim) S.fim = S.ini;
    }
    sincronizar();
  };
  document.getElementById('fim').oninput = e => {
    const v = Number(e.target.value);
    if (S.gran === 'mes') {
      const mi = mesDeSemana(S.ano, S.ini) || 1;
      setMeses(Math.min(mi, v), v);
    } else {
      S.fim = v; S.drill = null; if (S.fim < S.ini) S.ini = S.fim;
    }
    sincronizar();
  };
  sc.onchange = () => { S.cid = sc.value === '' ? null : Number(sc.value); sincronizar(); };
  document.getElementById('metrica').onchange = e => { S.metrica = e.target.value; sincronizar(); };
  document.getElementById('reset').onclick = () => {
    S.ano = D.ano_ref; S.ini = 1; S.fim = D.maxse[String(S.ano)]; S.cid = null;
    S.metrica = 'inc'; S.gran = 'mes'; S.drill = null;
    sincronizar();
  };
  document.getElementById('fim').min = 1;
  document.getElementById('ini').min = 1;
}

function ligarEventos(){
  // Curva e percentual: no modo mês, clicar abre as semanas do mês
  const clicouLinha = (e) => {
    const p = e.points[0];
    if (S.gran === 'mes') return detalharMes(Number(p.data.name), p.x);
    if (S.drill === null) { S.ano = Number(p.data.name); sincronizar(); }
  };
  document.getElementById('curva').on('plotly_click', clicouLinha);
  document.getElementById('percent').on('plotly_click', e => {
    if (e.points[0].data.name === '50%') return;
    clicouLinha(e);
  });
  // Sorotipo: no modo mês, clicar em uma barra abre as semanas desse mês
  document.getElementById('sorotipo').on('plotly_click', e => {
    if (S.gran === 'mes') detalharMes(S.ano, e.points[0].x);
  });
  document.getElementById('mapa').on('plotly_click', e => selecionarCidade(e.points[0].customdata[3]));
  document.getElementById('ranking').on('plotly_click', e => selecionarCidade(ORDEM_RANK[e.points[0].pointIndex]));
  document.getElementById('corpo').onclick = e => {
    const tr = e.target.closest('tr');
    if (tr) selecionarCidade(Number(tr.dataset.i));
  };
}

function renderDefasagem(){
  const el = document.getElementById('defasagem');
  if (!D.defasagem.length) {
    el.innerHTML = '<p class="vazio">Sem correlações válidas para exibir. Isso acontece quando os dados do INMET não foram carregados na execução. Verifique o log da execução no GitHub Actions.</p>';
    return;
  }
  Plotly.newPlot('defasagem', D.defasagem.map((t,i) => ({
    type:'scatter', mode:'lines+markers', name:t.name, x:t.x, y:t.y,
    line:{width:2.8, color:COR_DEF[i % COR_DEF.length]}, marker:{size:9},
    hovertemplate:'Clima antecede em %{x} semanas<br>r = %{y:.2f}<extra>' + t.name + '</extra>'
  })), Object.assign({}, BASE, {
    xaxis:{title:'Defasagem (semanas): o clima antecede os casos', dtick:1, gridcolor:'#EEEAE0'},
    yaxis:{title:'Correlação (Spearman, mediana)', zeroline:true, zerolinecolor:'#8A96A3', gridcolor:'#EEEAE0'}
  }), CFG);
}

iniciarControles();
sincronizar();
ligarEventos();
renderDefasagem();
</script>
</body></html>"""


# ---------------------------------------------------------------------------
# Dados embutidos na página
# ---------------------------------------------------------------------------
def dados_graficos(res):
    fech = res["fech"]
    pop = fech.groupby("cod6")["populacao"].first()
    caps = []
    for _, c in CAPITAIS.iterrows():
        p = pop.get(c["cod6"])
        caps.append({"n": c["cidade"], "u": c["uf"],
                     "la": round(float(c["lat"]), 3), "lo": round(float(c["lon"]), 3),
                     "p": None if p is None or pd.isna(p) else float(p)})
    pop_total = float(sum(c["p"] for c in caps if c["p"]))
    idx = {cod: i for i, cod in enumerate(CAPITAIS["cod6"])}
    rows = []
    for cod, a, s, k, ch, tp, ats, atn, s1, s2, s3, s4, ins in zip(
            fech["cod6"], fech["ano_se"], fech["se"], fech["casos"],
            fech["chuva_mm"], fech["temp_media_c"], fech["atr_sum"], fech["atr_n"],
            fech["sor1"], fech["sor2"], fech["sor3"], fech["sor4"], fech["inicio_se"]):
        rows.append([idx[cod], int(a), int(s), int(k),
                     None if pd.isna(ch) else round(float(ch), 2),
                     None if pd.isna(tp) else round(float(tp), 2),
                     0.0 if pd.isna(ats) else round(float(ats), 1), int(atn),
                     int(s1), int(s2), int(s3), int(s4),
                     mes_da_semana(ins, int(a))])
    maxse = {str(int(a)): int(g["se"].max()) for a, g in fech.groupby("ano_se")}
    anos = sorted(int(a) for a in fech["ano_se"].unique())

    # Defasagem: só pontos com r válido. Sem pontos, a página mostra uma mensagem.
    corr = res["corr"]
    validos = corr.dropna(subset=["r"]) if not corr.empty else corr
    defasagem = [{"name": NOMES_VAR.get(v, v),
                  "x": [int(k) for k in g["lag_semanas"]],
                  "y": [round(float(x), 3) for x in g["r"]]}
                 for v, g in validos.groupby("variavel")] if not validos.empty else []

    return {"caps": caps, "rows": rows, "maxse": maxse, "anos": anos,
            "ano_ref": int(res["ano_ref"]), "defasagem": defasagem, "pop_total": pop_total}


def gerar_html(res, atualizado):
    cards_html = "".join(
        f'<div class="card{" destaque" if c.get("destaque") else ""}{" pequeno" if c.get("pequeno") else ""}"'
        f' style="--acc:{ACENTOS[i % len(ACENTOS)]}">'
        f'<span class="rotulo">{hx.escape(c["titulo"])}</span>'
        f'<strong>{hx.escape(c["valor"])}</strong>'
        f'<small>{hx.escape(c["detalhe"])}</small></div>'
        for i, c in enumerate(res["cards"]))
    metodo = [
        "Casos: SINAN (DATASUS), por data de início dos sintomas. Os totais batem com a série oficial de casos prováveis do Ministério da Saúde, que exclui os casos descartados.",
        "Agrupamento mensal: cada semana epidemiológica é contada no mês em que cai a sua quarta-feira. Clique em um mês para ver as semanas dele; o seletor Visualizar por alterna entre meses e semanas.",
        f"Clima: INMET, estação mais próxima de cada capital (até {RAIO_ESTACAO_KM} km). Médias semanais só com pelo menos 70% das horas.",
        f"As últimas {SEMANAS_PROVISORIAS} semanas são provisórias, pelo atraso de notificação, e ficam fora dos indicadores. Por isso, o último mês do ano em andamento pode estar incompleto.",
        "População: estimativas do IBGE de 1º de julho de 2026, usadas também para os anos anteriores. A incidência de 2024 e 2025 é aproximada por isso.",
        "Incidência: casos do período divididos pela população da capital, multiplicado por 100 mil. Chuva média: média semanal de chuva do INMET no período filtrado.",
        f"Atraso de notificação: dias entre o início dos sintomas e a notificação. Valores fora de 0 a {ATRASO_MAX_DIAS} dias são desconsiderados.",
        "Sorotipo: contagem dos casos com sorotipo informado no SINAN (DENV-1 a DENV-4). Casos sem sorotipo não entram no gráfico de sorotipos.",
        "Percentual por ano: para cada ano, a soma acumulada de casos até o mês dividida pelo total do ano disponível.",
        "Correlações são descritivas e medidas em semanas. Clima e casos têm sazonalidade comum, o que pode gerar associação sem relação causal.",
    ]
    metodo_html = "".join(f"<li>{hx.escape(t)}</li>" for t in metodo)
    dados = dados_graficos(res)
    html_out = (HTML_TEMPLATE
                .replace("__ATUALIZADO__", hx.escape(atualizado))
                .replace("__SEMANA__", f"{res['se_ref']}/{res['ano_ref']}")
                .replace("__CARDS__", cards_html)
                .replace("__METODO__", metodo_html)
                .replace("__DADOS__", json.dumps(dados, ensure_ascii=False)))
    (DOCS / "index.html").write_text(html_out, encoding="utf-8")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Dengue x clima nas capitais.")
    ap.add_argument("--anos", nargs="+", type=int, default=[2024, 2025, 2026])
    args = ap.parse_args()
    anos = sorted(args.anos)
    for d in (DATA, FIGS, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    hoje = date.today()

    log("1/4 Casos (SINAN)")
    casos = pd.concat([ler_sinan(a) for a in anos], ignore_index=True)
    casos = casos.groupby(["cod6", "ano_se", "se"], as_index=False)[COLS_CASOS].sum()
    log(f"  {int(casos['casos'].sum()):,} casos nas capitais".replace(",", "."))

    log("2/4 Clima (INMET)")
    clima_list, metas_list = [], []
    for a in anos:
        try:
            c, m = ler_inmet(a)
        except Exception as e:  # um ano com problema não derruba a execução
            log(f"  INMET {a} falhou: {e}")
            continue
        if not c.empty:
            clima_list.append(c)
            metas_list.append(m)
    clima_est = pd.concat(clima_list, ignore_index=True) if clima_list else pd.DataFrame()
    metas = pd.concat(metas_list, ignore_index=True) if metas_list else pd.DataFrame()
    clima = clima_por_capital(clima_est, metas)
    if clima.empty:
        log("  nenhuma estação vinculada às capitais: KPIs climáticos ficarão vazios")
    else:
        clima = clima.drop_duplicates(["cod6", "ano_se", "se"], keep="last")
        log(f"  {clima['cod6'].nunique()} capitais com estação vinculada")

    log("3/4 Base e KPIs")
    pop = carregar_populacao()
    base = montar_base(casos, clima, anos, pop, hoje)
    base.to_csv(DATA / "casos_clima_semanal.csv", index=False, encoding="utf-8-sig",
                float_format="%.2f", date_format="%Y-%m-%d")
    res = calcular(base, anos)

    n_validos = int(res["corr"]["r"].notna().sum()) if not res["corr"].empty else 0
    if n_validos == 0:
        log("  AVISO: sem correlações válidas (clima ausente ou insuficiente). "
            "A seção de defasagem ficará vazia na página.")
    else:
        log(f"  {n_validos} pontos de correlação válidos")

    pd.DataFrame([{"indicador": c["titulo"], "valor": c["valor"], "detalhe": c["detalhe"]}
                  for c in res["cards"]]).to_csv(DATA / "kpis.csv", index=False, encoding="utf-8-sig")
    res["corr"].to_csv(DATA / "correlacoes_defasagem.csv", index=False, encoding="utf-8-sig")

    log("4/4 Página interativa")
    gerar_html(res, datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M"))
    log(f"Pronto. Abra {DOCS / 'index.html'}")


if __name__ == "__main__":
    main()