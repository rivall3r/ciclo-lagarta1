import math

import streamlit as st
import cv2
import numpy as np

st.set_page_config(
    page_title="Monitoramento da Mariposa",
    layout="wide"
)

st.title("Sistema de Monitoramento da Mariposa-do-Cartucho")
st.write("Protótipo acadêmico de monitoramento agrícola.")

st.divider()

# ==========================================
# LÓGICA DE CÁLCULO
# ==========================================

def n1(valor):
    """Número com no máximo 1 casa decimal, no padrão brasileiro."""
    texto = f"{valor:,.1f}".removesuffix(".0")
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def pontos_capturas(capturas):
    return min(capturas * 3, 40)  # máximo 40


def pontos_vento(vento):
    return 30 if vento == "Sim" else 0  # máximo 30


def pontos_clima(temperatura, umidade):
    pontos = 0
    if 25 <= temperatura <= 30:
        pontos += 15
    if 60 <= umidade <= 80:
        pontos += 15
    return pontos  # máximo 30


def porcentagem_atacadas(atacadas, avaliadas):
    if avaliadas <= 0:
        return None
    return (atacadas / avaliadas) * 100


def media_capturas(total, armadilhas):
    if armadilhas <= 0:
        return None
    return total / armadilhas


def taxa_variacao(anterior, atual):
    if anterior <= 0:
        return None
    return ((atual - anterior) / anterior) * 100


# Contorno da silhueta de referência (sem as antenas)
SILHUETA = np.array([
    [40, 252], [59, 351], [97, 438], [129, 479], [180, 503],
    [371, 500], [272, 537], [232, 581], [225, 606], [272, 701],
    [346, 760], [406, 783], [501, 792], [539, 784], [619, 715],
    [688, 556], [705, 814], [722, 866], [757, 921], [770, 924],
    [810, 874], [831, 815], [848, 556], [919, 718], [995, 783],
    [1028, 792], [1130, 783], [1195, 758], [1264, 701], [1311, 605],
    [1301, 576], [1261, 535], [1166, 500], [1357, 503], [1407, 479],
    [1439, 438], [1477, 351], [1495, 232], [1479, 171], [1459, 148],
    [1317, 149], [1230, 180], [869, 360], [838, 336], [839, 292],
    [782, 232], [750, 234], [693, 301], [698, 336], [666, 359],
    [306, 180], [178, 142], [70, 152], [48, 194]
], dtype=np.int32)


def detectar_mariposas(imagem):
    """Devolve os contornos vermelhos com formato parecido com a silhueta."""
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)

    # O vermelho fica nas duas pontas da escala de tons
    mascara = (
        cv2.inRange(hsv, (0, 100, 60), (8, 255, 255))
        | cv2.inRange(hsv, (165, 100, 60), (180, 255, 255))
    )

    # Remove pontos soltos e fecha pequenas falhas
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, nucleo)

    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    area_minima = imagem.shape[0] * imagem.shape[1] * 0.002
    encontradas = []

    for contorno in contornos:
        area = cv2.contourArea(contorno)

        if area < area_minima:
            continue

        # Quanto menor a diferença, mais parecido o formato
        diferenca = cv2.matchShapes(
            contorno, SILHUETA, cv2.CONTOURS_MATCH_I3, 0
        )

        # Solidez: descarta formas sem reentrâncias (círculos, quadrados)
        solidez = area / cv2.contourArea(cv2.convexHull(contorno))

        if diferenca < 0.3 and 0.6 <= solidez <= 0.94:
            encontradas.append(contorno)

    return encontradas


# ==========================================
# 1. RISCO EM 24 HORAS
# ==========================================

st.header("1. Risco em 24 horas")

col1, col2 = st.columns(2)

with col1:
    capturas_24h = st.number_input(
        "Capturas por armadilha nas últimas 24h",
        min_value=0,
        value=4,
        step=1
    )

    temperatura = st.number_input(
        "Temperatura (°C)",
        min_value=-10.0,
        max_value=60.0,
        value=27.0
    )

with col2:
    vento = st.selectbox(
        "Vento sopra das armadilhas em direção à lavoura?",
        ["Não", "Sim"]
    )

    umidade = st.number_input(
        "Umidade do ar (%)",
        min_value=0,
        max_value=100,
        value=72
    )

p1 = pontos_capturas(capturas_24h)
p2 = pontos_vento(vento)
p3 = pontos_clima(temperatura, umidade)
total_risco = math.floor(p1 + p2 + p3 + 0.5)  # máximo 100

if total_risco >= 65:
    st.error(
        f"**VERMELHO**: {total_risco} de 100 pontos. Alto risco estimado. "
        "Intensificar as inspeções e verificar as armadilhas."
    )
elif total_risco >= 35:
    st.warning(
        f"**AMARELO**: {total_risco} de 100 pontos. Risco moderado. "
        "Reforçar a vistoria e acompanhar as armadilhas."
    )
else:
    st.success(f"**VERDE**: {total_risco} de 100 pontos. Baixo risco estimado.")

st.markdown(
    f"- Capturas: {n1(p1)} de 40 pontos\n"
    f"- Vento: {p2} de 30 pontos\n"
    f"- Temperatura e umidade: {p3} de 30 pontos"
)

st.caption(
    "Verde abaixo de 35, amarelo de 35 a 64, vermelho a partir de 65. "
    "Os pesos e limites são hipóteses de estudo e precisam ser validados "
    "com dados reais de campo e um engenheiro agrônomo."
)

st.divider()

# ==========================================
# 2. ALERTA POPULACIONAL
# ==========================================

st.header("2. Alerta populacional")

# IDENTIFICAÇÃO VISUAL
st.subheader("Identificação visual simulada")

foto = st.camera_input("Fotografe o objeto para realizar o scan")

quantidade_mariposas = 0

if foto is not None:

    arquivo = np.frombuffer(foto.getvalue(), np.uint8)
    imagem = cv2.imdecode(arquivo, cv2.IMREAD_COLOR)

    imagem_resultado = imagem.copy()

    for contorno in detectar_mariposas(imagem):

        quantidade_mariposas += 1
        x, y, w, h = cv2.boundingRect(contorno)

        # Contorna de amarelo e numera a mariposa
        cv2.drawContours(imagem_resultado, [contorno], -1, (0, 255, 255), 2)

        cv2.putText(
            imagem_resultado,
            str(quantidade_mariposas),
            (x, max(y - 5, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    st.image(
        cv2.cvtColor(imagem_resultado, cv2.COLOR_BGR2RGB),
        caption="Regiões identificadas pelo sensor simulado",
        width="stretch"
    )

    st.metric(
        "Regiões identificadas no scan",
        quantidade_mariposas
    )

    st.caption(
        "A contagem representa regiões compatíveis com os critérios "
        "visuais, não uma identificação biológica confirmada."
    )

else:
    st.info("Aguardando uma fotografia para realizar a identificação.")

st.divider()

# COMPARAÇÃO POPULACIONAL
st.subheader("Monitoramento da população")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Observações no período atual",
        quantidade_mariposas
    )

with col2:
    capturas_anteriores = st.number_input(
        "Observações no período anterior",
        min_value=0,
        value=3,
        step=1
    )

# ANÁLISE DA VARIAÇÃO
if foto is not None:

    diferenca = quantidade_mariposas - capturas_anteriores
    variacao = taxa_variacao(capturas_anteriores, quantidade_mariposas)

    if diferenca > 0:
        st.warning("ALERTA: Aumento na quantidade de regiões identificadas!")
    elif diferenca < 0:
        st.success("Redução na quantidade de regiões identificadas.")
    else:
        st.info("A quantidade de regiões identificadas permaneceu estável.")

    if variacao is None:
        st.metric("Novas observações", diferenca)
    else:
        sinal = "+" if diferenca > 0 else ""
        st.metric(
            "Variação observada",
            f"{sinal}{n1(variacao)}%",
            f"{diferenca:+d} observações",
            delta_color="inverse" if diferenca else "off"
        )

    st.caption(
        "A comparação utiliza a contagem do scan atual e o valor "
        "informado manualmente para o período anterior. "
        "Os resultados são demonstrativos."
    )

st.divider()

# ==========================================
# 3. INDICADORES
# ==========================================

st.header("3. Indicadores")

col1, col2 = st.columns(2)

with col1:
    atacadas = st.number_input("Plantas atacadas", min_value=0, value=12, step=1)
    avaliadas = st.number_input("Plantas avaliadas", min_value=0, value=100, step=1)

with col2:
    total_capturas = st.number_input(
        "Total de mariposas capturadas", min_value=0, value=42, step=1
    )
    armadilhas = st.number_input("Número de armadilhas", min_value=0, value=6, step=1)

pct = porcentagem_atacadas(atacadas, avaliadas)
media = media_capturas(total_capturas, armadilhas)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Plantas atacadas (%)",
        "—" if pct is None else f"{n1(pct)}%",
        help="(atacadas ÷ avaliadas) × 100"
    )

with col2:
    st.metric(
        "Média de capturas",
        "—" if media is None else n1(media),
        help="total ÷ número de armadilhas"
    )

st.divider()

# ==========================================
# PROFISSIONAIS, FERRAMENTAS E CUSTOS (valores fixos)
# ==========================================

st.header("Profissionais, ferramentas e custos")

st.markdown("""
| Item | Valor mensal | Profissional adicional |
|---|---:|---:|
| Cientista de Dados / Analista de Dados | R$ 10.763,70 | R$ 7.000,00 |
| Engenheiro de Dados | R$ 14.719,43 | |
| Engenheiro de Machine Learning | R$ 15.274,00 | |
| Engenheiro Agrônomo / Técnico | R$ 9.780,86 | R$ 3.845,00 |
| Custos de pessoal | R$ 25.000,00 | |
| Custos operacionais | R$ 55.000,00 | |
""".replace("$", "\\$"))

col1, col2 = st.columns(2)

with col1:
    st.metric("Total mensal (salários + custos)", "R$ 145.227,99")

with col2:
    st.metric("Total em 6 meses", "R$ 871.367,94")

st.divider()

st.caption("Protótipo acadêmico — Sistema de monitoramento agrícola.")