# UNIVERSIDADE FEDERAL DA FRONTEIRA SUL - UFFS - Campus Erechim
# Probabilidade e Estatística - Trabalho II
# Giovanna dos Santos e Germano Bertan

import math
from scipy import stats


# ---------------- Funções auxiliares ----------------

def hipoteses(param, valor, lado):
    if lado == "bilateral":
        return f"{param} = {valor}", f"{param} ≠ {valor}"
    if lado == "direita":
        return f"{param} = {valor}", f"{param} > {valor}"
    if lado == "esquerda":
        return f"{param} = {valor}", f"{param} < {valor}"
    raise ValueError("lado tem que ser 'bilateral', 'direita' ou 'esquerda'")


def resultado_teste(param, valor, lado, estat, dist, nome_dist, alpha):
    h0, h1 = hipoteses(param, valor, lado)

    if lado == "bilateral":
        p_valor = 2 * min(dist.cdf(estat), dist.sf(estat))
        critico = (dist.ppf(alpha / 2), dist.ppf(1 - alpha / 2))
    elif lado == "direita":
        p_valor = dist.sf(estat)
        critico = dist.ppf(1 - alpha)
    else:
        p_valor = dist.cdf(estat)
        critico = dist.ppf(alpha)

    if p_valor < alpha:
        conclusao = "Rejeita H0"
    else:
        conclusao = "Não rejeita H0"

    return {
        "H0": h0,
        "H1": h1,
        "distribuicao": nome_dist,
        "estatistica_teste": estat,
        "valor_critico": critico,
        "p_valor": p_valor,
        "conclusao": conclusao,
    }


def dist_media(n, sigma, s):
    if sigma is not None:
        return sigma, stats.norm(), "Normal (Z) - variância conhecida"
    if s is None:
        raise ValueError("Informe sigma ou s")
    if n >= 30:
        return s, stats.norm(), "Normal (Z) - variância desconhecida, n >= 30"
    return s, stats.t(n - 1), f"t de Student ({n - 1} gl)"


def mostrar(titulo, resultado):
    print(f"\n--- {titulo} ---")
    for chave, valor in resultado.items():
        if isinstance(valor, float):
            valor = round(float(valor), 4)
        elif isinstance(valor, tuple):
            valor = tuple(round(float(v), 4) for v in valor)
        print(f"{chave}: {valor}")


# ---------------- A) INTERVALOS DE CONFIANÇA ----------------

# 1 - Média (variância conhecida ou desconhecida)
def ic_media(media, n, confianca=0.95, sigma=None, s=None):
    desvio, dist, nome = dist_media(n, sigma, s)
    alpha = 1 - confianca
    critico = dist.ppf(1 - alpha / 2)
    erro = critico * desvio / math.sqrt(n)

    return {
        "distribuicao": nome,
        "estimativa_pontual": media,
        "margem_erro": erro,
        "limite_inferior": media - erro,
        "limite_superior": media + erro,
    }


# 2 - Proporção
def ic_proporcao(x, n, confianca=0.95, N=None):
    p = x / n
    alpha = 1 - confianca
    z = stats.norm.ppf(1 - alpha / 2)
    ep = math.sqrt(p * (1 - p) / n)
    nome = "Normal (Z)"

    # N < 20n
    if N is not None and N < 20 * n:
        ep = ep * math.sqrt((N - n) / (N - 1))
        nome += " com correção para população finita"

    erro = z * ep
    return {
        "distribuicao": nome,
        "estimativa_pontual": p,
        "margem_erro": erro,
        "limite_inferior": p - erro,
        "limite_superior": p + erro,
    }


# 3 - Variância
def ic_variancia(var, n, confianca=0.95):
    gl = n - 1
    alpha = 1 - confianca
    chi_esq = stats.chi2.ppf(alpha / 2, gl)
    chi_dir = stats.chi2.ppf(1 - alpha / 2, gl)

    li = gl * var / chi_dir
    ls = gl * var / chi_esq

    return {
        "distribuicao": f"Qui-quadrado ({gl} gl)",
        "estimativa_pontual": var,
        "margem_erro": (ls - li) / 2,
        "limite_inferior": li,
        "limite_superior": ls,
    }


# ---------------- B) TESTES DE HIPÓTESES ----------------

# 1 - Média

# a) uma média em relação a um valor padrão
def teste_media(media, mu0, n, alpha=0.05, lado="bilateral", sigma=None, s=None):
    desvio, dist, nome = dist_media(n, sigma, s)
    z = (media - mu0) / (desvio / math.sqrt(n))
    return resultado_teste("μ", mu0, lado, z, dist, nome, alpha)


# b) e c) duas médias, variâncias conhecidas ou desconhecidas
def teste_duas_medias(media1, n1, media2, n2, alpha=0.05, lado="bilateral",
                      sigma1=None, sigma2=None, s1=None, s2=None):
    if sigma1 is not None and sigma2 is not None:
        ep = math.sqrt(sigma1 ** 2 / n1 + sigma2 ** 2 / n2)
        dist = stats.norm()
        nome = "Normal (Z) - variâncias conhecidas"

    elif s1 is not None and s2 is not None:
        if n1 >= 30 and n2 >= 30:
            ep = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
            dist = stats.norm()
            nome = "Normal (Z) - variâncias desconhecidas, n1 e n2 >= 30"
        else:
            # teste F
            f = teste_duas_variancias(s1 ** 2, n1, s2 ** 2, n2, alpha)
            if f["conclusao"] == "Não rejeita H0":
                gl = n1 + n2 - 2
                sp2 = ((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / gl
                ep = math.sqrt(sp2 * (1 / n1 + 1 / n2))
                nome = f"t de Student ({gl} gl) - variâncias iguais"
            else:
                v1 = s1 ** 2 / n1
                v2 = s2 ** 2 / n2
                ep = math.sqrt(v1 + v2)
                gl = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
                nome = f"t de Student ({gl:.2f} gl) - variâncias diferentes"
            dist = stats.t(gl)
    else:
        raise ValueError("Informe sigma1 e sigma2 ou s1 e s2")

    z = (media1 - media2) / ep
    return resultado_teste("μ1", "μ2", lado, z, dist, nome, alpha)


# 2 - Proporção

# a) uma proporção em relação a um valor padrão
def teste_proporcao(x, n, p0, alpha=0.05, lado="bilateral"):
    p = x / n
    z = (p - p0) / math.sqrt(p0 * (1 - p0) / n)
    return resultado_teste("p", p0, lado, z, stats.norm(), "Normal (Z)", alpha)


# b) duas proporções
def teste_duas_proporcoes(x1, n1, x2, n2, alpha=0.05, lado="bilateral"):
    p1 = x1 / n1
    p2 = x2 / n2
    p = (x1 + x2) / (n1 + n2)
    z = (p1 - p2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return resultado_teste("p1", "p2", lado, z, stats.norm(), "Normal (Z)", alpha)


# 3 - Variância

# a) uma variância em relação a um valor padrão
def teste_variancia(var, var0, n, alpha=0.05, lado="bilateral"):
    gl = n - 1
    chi = gl * var / var0
    return resultado_teste("σ²", var0, lado, chi, stats.chi2(gl), f"Qui-quadrado ({gl} gl)", alpha)


# b) homogeneidade entre duas variâncias
def teste_duas_variancias(var1, n1, var2, n2, alpha=0.05, lado="bilateral"):
    f = var1 / var2
    gl1, gl2 = n1 - 1, n2 - 1
    return resultado_teste("σ1²", "σ2²", lado, f, stats.f(gl1, gl2),
                           f"F de Snedecor ({gl1}, {gl2} gl)", alpha)


# ---------------- C) ERRO TIPO II E TAMANHO DA AMOSTRA ----------------

# 1 - Erro tipo II
def erro_tipo2(mu0, mu1, sigma, n, alpha=0.05, lado="bilateral"):
    ep = sigma / math.sqrt(n)

    # região de aceitação
    if lado == "bilateral":
        z = stats.norm.ppf(1 - alpha / 2)
        a, b = mu0 - z * ep, mu0 + z * ep
    elif lado == "direita":
        z = stats.norm.ppf(1 - alpha)
        a, b = -math.inf, mu0 + z * ep
    else:
        z = stats.norm.ppf(1 - alpha)
        a, b = mu0 - z * ep, math.inf

    real = stats.norm(mu1, ep)
    beta = real.cdf(b) - real.cdf(a)

    return {
        "regiao_aceitacao": (a, b),
        "beta": beta,
        "poder": 1 - beta,
    }


# 2 - Tamanho mínimo da amostra
def tamanho_amostra(mu0, mu1, sigma, alpha=0.05, beta=0.10, lado="bilateral"):
    if lado == "bilateral":
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(1 - beta)

    n = ((z_alpha + z_beta) * sigma / (mu1 - mu0)) ** 2
    return math.ceil(n)


# ---------------- D) REGRESSÃO LINEAR ----------------

def regressao_linear(x, y):
    n = len(x)
    soma_x = sum(x)
    soma_y = sum(y)
    soma_xy = sum(xi * yi for xi, yi in zip(x, y))
    soma_x2 = sum(xi ** 2 for xi in x)
    soma_y2 = sum(yi ** 2 for yi in y)

    b = (n * soma_xy - soma_x * soma_y) / (n * soma_x2 - soma_x ** 2)
    a = soma_y / n - b * soma_x / n

    r = (n * soma_xy - soma_x * soma_y) / math.sqrt(
        (n * soma_x2 - soma_x ** 2) * (n * soma_y2 - soma_y ** 2))

    return {
        "a": a,
        "b": b,
        "equacao": f"y = {a:.4f} + {b:.4f}x",
        "r": r,
        "r2": r ** 2,
    }


def prever(reg, x):
    return reg["a"] + reg["b"] * x


# ---------------- EXEMPLOS ----------------

if __name__ == "__main__":

    print("========== A) INTERVALOS DE CONFIANÇA ==========")

    mostrar("1 - Média (variância conhecida)",
            ic_media(media=498, n=36, confianca=0.95, sigma=12))

    mostrar("1 - Média (variância desconhecida)",
            ic_media(media=27.5, n=16, confianca=0.95, s=4.2))

    mostrar("2 - Proporção",
            ic_proporcao(x=220, n=400, confianca=0.95))

    mostrar("2 - Proporção (população finita)",
            ic_proporcao(x=38, n=100, confianca=0.95, N=1500))

    mostrar("3 - Variância",
            ic_variancia(var=16, n=20, confianca=0.95))

    print("\n========== B) TESTES DE HIPÓTESES ==========")

    mostrar("1a - Uma média",
            teste_media(media=970, mu0=1000, n=25, alpha=0.05, lado="esquerda", s=60))

    mostrar("1b - Duas médias (variâncias conhecidas)",
            teste_duas_medias(media1=82, n1=40, media2=79, n2=50, sigma1=5, sigma2=6))

    mostrar("1c - Duas médias (variâncias desconhecidas)",
            teste_duas_medias(media1=74.5, n1=12, media2=69.8, n2=10, s1=6.2, s2=7.1))

    mostrar("2a - Uma proporção",
            teste_proporcao(x=170, n=200, p0=0.90, lado="esquerda"))

    mostrar("2b - Duas proporções",
            teste_duas_proporcoes(x1=120, n1=300, x2=90, n2=280))

    mostrar("3a - Uma variância",
            teste_variancia(var=0.07, var0=0.04, n=15, lado="direita"))

    mostrar("3b - Duas variâncias",
            teste_duas_variancias(var1=25, n1=15, var2=12, n2=18))

    print("\n========== C) ERRO TIPO II E TAMANHO DA AMOSTRA ==========")

    mostrar("1 - Erro tipo II",
            erro_tipo2(mu0=100, mu1=105, sigma=15, n=36, alpha=0.05, lado="direita"))

    n = tamanho_amostra(mu0=100, mu1=105, sigma=15, alpha=0.05, beta=0.10, lado="direita")
    print("\n--- 2 - Tamanho mínimo da amostra ---")
    print("n =", n)

    print("\n========== D) REGRESSÃO LINEAR ==========")

    x = [1, 2, 3, 4, 5, 6, 7, 8]
    y = [3.5, 4.8, 4.2, 6.0, 6.5, 6.1, 7.8, 8.2]

    reg = regressao_linear(x, y)
    mostrar("Regressão linear", reg)
    print("y para x = 6:", round(prever(reg, 6), 2))
