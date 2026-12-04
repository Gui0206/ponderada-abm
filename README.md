# Ponderada: um Transformer para o abM

**Nome:** Guilherme Holanda Marques

**Matrícula:** A2025.1A.0116

## Como rodar os testes

```sh
python -m pip install -r requirements.txt
python -m pytest testes -q
```

## Arquivos da entrega

- `modelo.py` e `analise.py` implementam o modelo e as análises.
- `ponderada.ipynb` contém as saídas da execução com a matrícula acima, registradas em `resultados.json`.
- `caderno.pdf` contém as respostas da versão ajustada e os números do notebook oficial em todos os quadros.

Como análise complementar, `experimentos_caderno.py` reproduz os resultados das três sementes em `resultados_caderno.json`. Esses experimentos usam um token de leitura dedicado e posições sorteadas.

## Um Transformer resolve o abM melhor que uma RNN?

Na minha variante, com gap 3 e três letras possíveis, a vantagem observada dependeu do comprimento e do modelo recorrente.

| Experimento do notebook | Transformer | RNN simples | LSTM |
| --- | ---: | ---: | ---: |
| 16 posições | 100% | 100% | 100% |
| 40 posições, com novo treino | 100% | 34,20% | 100% |

Nos experimentos complementares, Transformer e RNN simples acertaram 100% das sequências inéditas de 16 posições nas três sementes. Com 40 posições, o Transformer superou a RNN simples nas três. Suas acurácias foram 52,05%, 77,15% e 72,40%, frente a 34,35%, 33,00% e 60,60% da RNN, respectivamente.

Os números sustentam uma vantagem sobre a **RNN simples com 40 posições**, para os dados e as configurações testados. Com 16 posições, os resultados foram iguais. A LSTM também alcançou 100% com 40 posições no notebook oficial. Como os modelos têm números de parâmetros diferentes e foram treinados do zero em cada comprimento, os resultados não isolam o efeito da arquitetura nem mostram que um modelo treinado com 16 posições generaliza para 40. No teste específico de posições inéditas do marcador, o Transformer do notebook acertou 100% nas posições vistas e 50,15% nas novas.
