# Trabalho II - Probabilidade e Estatística

Giovanna dos Santos e Germano Bertan

## Como rodar

Precisa do Python 3 e do scipy:

```
pip install scipy
```

Depois é só rodar:

```
python estatistica.py
```

Isso roda os exemplos que estão no final do arquivo.

Tudo está no `estatistica.py`, dividido em:

- A) Intervalos de confiança
- B) Testes de hipóteses
- C) Erro tipo II e tamanho da amostra
- D) Regressão linear

## Parâmetros

- `media`, `media1`, `media2` - média amostral
- `n`, `n1`, `n2` - tamanho da amostra
- `N` - tamanho da população (opcional, usado quando N < 20n)
- `x`, `x1`, `x2` - número de sucessos na amostra
- `sigma`, `sigma1`, `sigma2` - desvio padrão populacional (variância conhecida)
- `s`, `s1`, `s2` - desvio padrão amostral (variância desconhecida)
- `var`, `var1`, `var2` - variância amostral
- `mu0`, `p0`, `var0` - valor da média, proporção ou variância em H0
- `mu1` - média verdadeira (erro tipo II e tamanho da amostra)
- `confianca` - nível de confiança, ex: 0.95
- `alpha` - nível de significância, ex: 0.05
- `beta` - probabilidade do erro tipo II
- `lado` - `"bilateral"`, `"direita"` (H1: >) ou `"esquerda"` (H1: <)

## Funções

Intervalos de confiança (retornam estimativa pontual, margem de erro e limites):

- `ic_media(media, n, confianca, sigma=None, s=None)`
- `ic_proporcao(x, n, confianca, N=None)`
- `ic_variancia(var, n, confianca)`

Testes de hipóteses (retornam H0, H1, estatística de teste, valor crítico, p-valor e conclusão):

- `teste_media(media, mu0, n, alpha, lado, sigma=None, s=None)`
- `teste_duas_medias(media1, n1, media2, n2, alpha, lado, sigma1, sigma2, s1, s2)`
- `teste_proporcao(x, n, p0, alpha, lado)`
- `teste_duas_proporcoes(x1, n1, x2, n2, alpha, lado)`
- `teste_variancia(var, var0, n, alpha, lado)`
- `teste_duas_variancias(var1, n1, var2, n2, alpha, lado)`

Passando `sigma` usa Z. Passando `s` usa t se n < 30 e Z se n >= 30.

Erro tipo II e tamanho da amostra:

- `erro_tipo2(mu0, mu1, sigma, n, alpha, lado)` - retorna região de aceitação, beta e poder
- `tamanho_amostra(mu0, mu1, sigma, alpha, beta, lado)` - retorna o n mínimo

Regressão linear:

- `regressao_linear(x, y)` - recebe duas listas com os dados e retorna a, b, equação, r e r²
- `prever(reg, x)` - recebe o resultado da regressão e um valor de x, retorna o y estimado

## Exemplo

Para usar as funções em outro programa (com o arquivo na mesma pasta):

```python
import estatistica as est

r = est.teste_media(media=970, mu0=1000, n=25, alpha=0.05, lado="esquerda", s=60)
est.mostrar("Teste uma média", r)
```
