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

def reais(valor):
    texto = f"{valor:,.2f}"
    texto = texto.replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {texto}"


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


def custo_por_hectare(custo, area):
    if area <= 0:
        return None
    return custo / area


# ==========================================
# 1. RISCO EM 24 HORAS
# ==========================================

st.header("🌤️ 1. Risco em 24 horas")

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

st.header("🦋 2. Alerta populacional")

# IDENTIFICAÇÃO VISUAL
st.subheader("Identificação visual simulada")

foto = st.camera_input("Fotografe o objeto para realizar o scan")

quantidade_mariposas = 0

if foto is not None:

    arquivo = np.frombuffer(foto.getvalue(), np.uint8)
    imagem = cv2.imdecode(arquivo, cv2.IMREAD_COLOR)

    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)

    # Faixa ilustrativa de cor marrom
    inferior = np.array([5, 35, 30])
    superior = np.array([25, 255, 220])

    mascara = cv2.inRange(hsv, inferior, superior)

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    altura, largura = imagem.shape[:2]
    area_imagem = altura * largura

    imagem_resultado = imagem.copy()

    for contorno in contornos:

        area = cv2.contourArea(contorno)

        if area > area_imagem * 0.01:

            x, y, w, h = cv2.boundingRect(contorno)

            proporcao = w / h if h > 0 else 0

            if 0.4 <= proporcao <= 3.0:

                quantidade_mariposas += 1

                # Preenche a região identificada de vermelho
                cv2.drawContours(
                    imagem_resultado,
                    [contorno],
                    -1,
                    (0, 0, 255),
                    cv2.FILLED
                )

                # Numera a região identificada
                cv2.putText(
                    imagem_resultado,
                    str(quantidade_mariposas),
                    (x, max(y - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

    st.image(
        cv2.cvtColor(imagem_resultado, cv2.COLOR_BGR2RGB),
        caption="Regiões identificadas pelo sensor simulado",
        use_container_width=True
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

    if quantidade_mariposas > capturas_anteriores:

        st.warning("ALERTA: Aumento na quantidade de regiões identificadas!")

        if variacao is not None:
            st.metric(
                "Aumento populacional observado",
                f"+{variacao:.1f}%",
                f"+{diferenca} observações"
            )
        else:
            st.metric(
                "Novas observações",
                f"+{diferenca}"
            )

    elif quantidade_mariposas < capturas_anteriores:

        st.success("Redução na quantidade de regiões identificadas.")

        if variacao is not None:
            st.metric(
                "Variação observada",
                f"{variacao:.1f}%",
                f"{diferenca} observações"
            )
        else:
            st.metric(
                "Variação observada",
                "Sem base anterior para calcular percentual"
            )

    else:

        st.info("A quantidade de regiões identificadas permaneceu estável.")

        st.metric(
            "Variação observada",
            "0%",
            "Sem alteração"
        )

    st.caption(
        "A comparação utiliza a contagem do scan atual e o valor "
        "informado manualmente para o período anterior. "
        "Os resultados são demonstrativos."
    )

st.divider()

# INDICADORES
st.subheader("Indicadores")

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
# 3. ALERTA FINANCEIRO
# ==========================================

st.header("💰 3. Alerta financeiro")

st.subheader("Orçamento")

col1, col2 = st.columns(2)

with col1:
    custos = st.number_input(
        "Custos operacionais (R$)",
        min_value=0.0,
        value=300.0,
        step=50.0
    )

    monitoramento = st.number_input(
        "Gastos com monitoramento (R$)",
        min_value=0.0,
        value=100.0,
        step=50.0
    )

with col2:
    prejuizo = st.number_input(
        "Prejuízo financeiro estimado (R$)",
        min_value=0.0,
        value=200.0,
        step=50.0
    )

    orcamento = st.number_input(
        "Orçamento disponível (R$)",
        min_value=0.0,
        value=500.0,
        step=50.0
    )

total_gastos = custos + monitoramento

st.metric("Total de gastos", reais(total_gastos))
st.metric("Prejuízo estimado", reais(prejuizo))

if total_gastos > orcamento:
    st.error("Alerta: os gastos ultrapassaram o orçamento!")
else:
    st.success("Gastos dentro do orçamento disponível.")

st.divider()

st.subheader("Custos mensais do projeto")

col1, col2 = st.columns(2)

with col1:
    cientista = st.number_input("Cientista de Dados (R$)", min_value=0.0, value=10763.70)
    eng_dados = st.number_input("Engenheiro de Dados (R$)", min_value=0.0, value=14719.43)
    eng_ml = st.number_input(
        "Engenheiro de Machine Learning (R$)", min_value=0.0, value=15274.00
    )
    meses = st.number_input("Meses de projeto", min_value=1, value=4, step=1)

with col2:
    tecnologia = st.number_input(
        "Tecnologia e armazenamento (R$)", min_value=0.0, value=500.0
    )
    deslocamento = st.number_input("Deslocamento (R$)", min_value=0.0, value=400.0)
    equipamentos = st.number_input(
        "Equipamentos e manutenção (R$)", min_value=0.0, value=600.0
    )

equipe = cientista + eng_dados + eng_ml
outras = tecnologia + deslocamento + equipamentos
mensal = equipe + outras

col1, col2 = st.columns(2)

with col1:
    st.metric("Equipe (3 profissionais)", reais(equipe))
    st.metric("Total mensal", reais(mensal))

with col2:
    st.metric("Outras despesas", reais(outras))
    st.metric(f"Total em {meses} meses", reais(mensal * meses))

st.caption("Salários sem encargos trabalhistas nem benefícios.")

# CUSTO POR HECTARE
st.subheader("Custo por hectare")

col1, col2 = st.columns(2)

with col1:
    custo_total = st.number_input("Custo total (R$)", min_value=0.0, value=42257.13)

with col2:
    area = st.number_input("Área monitorada (hectares)", min_value=0.0, value=120.0)

por_hectare = custo_por_hectare(custo_total, area)

st.metric(
    "Custo por hectare",
    "—" if por_hectare is None else reais(por_hectare),
    help="custo total ÷ área"
)

st.divider()

st.caption("Protótipo acadêmico — Sistema de monitoramento agrícola.")