"""Ferramentas de análise para a ponderada do abM.

Você implementa duas funções, marcadas com TODO:

  1. regra_da_maioria   (a referência para o modelo sem posição)
  2. teste_de_troca     (o teste que mostra o que o modelo de fato usa)

O resto vem pronto. Não mude nomes nem assinaturas.
"""
from __future__ import annotations

import numpy as np
import torch

from abm import prever


def regra_da_maioria(X, k: int) -> np.ndarray:
    """Para cada sequência, responde o símbolo que mais aparece nela, ignorando o M.

    X: array (n, T) com ids; os símbolos são 0..k-1 e o M é o id k.
    Empate: responde o menor id entre os empatados.
    Devolve um array (n,) de ids.

    Exemplo (k = 2, a = 0, b = 1, M = 2):
        [0, 1, 1, 2, 0, 1] -> 1        (três b contra dois a)
        [0, 1, 2, 1, 0]    -> 0        (empate 2 a 2: o menor id)
    """
    # TODO: regra da maioria
    X = np.asarray(X)
    contagens = (X[:, :, None] == np.arange(k)).sum(axis=1)
    return contagens.argmax(axis=1)


def posicao_de_controle(p, gap: int) -> np.ndarray:
    """A posição vizinha do alvo usada como controle no teste de troca.

    É a posição logo antes do alvo; se o alvo está na posição 0, a logo depois.
    Nunca é o M nem o alvo.
    """
    alvo = np.asarray(p) - gap
    return np.where(alvo - 1 >= 0, alvo - 1, alvo + 1)


def teste_de_troca(modelo, X, p, gap: int, k: int) -> dict:
    """Troca um símbolo e vê se a resposta do modelo muda.

    Duas trocas, cada uma numa cópia de X:
      - no alvo (posição p - gap): o símbolo s vira (s + 1) % k;
      - no controle (posicao_de_controle(p, gap)): o símbolo s vira (s + 1) % k.

    Use prever(modelo, X) para obter as respostas (ids).

    Devolve um dicionário com:
      "segue_troca":   fração das sequências em que, depois da troca no alvo,
                       o modelo responde exatamente o novo símbolo do alvo;
      "muda_controle": fração das sequências em que, depois da troca no controle,
                       a resposta é diferente da resposta original.

    Um modelo que resolve o abM de verdade tem segue_troca perto de 1 e
    muda_controle perto de 0.
    """
    # TODO: teste de troca
    X = np.asarray(X)
    p = np.asarray(p)
    linhas = np.arange(len(X))
    alvo = p - gap
    controle = posicao_de_controle(p, gap)

    novo_alvo = (X[linhas, alvo] + 1) % k
    X_alvo = X.copy()
    X_alvo[linhas, alvo] = novo_alvo
    X_controle = X.copy()
    X_controle[linhas, controle] = (X[linhas, controle] + 1) % k

    original = prever(modelo, X)
    return {
        "segue_troca": float(np.mean(prever(modelo, X_alvo) == novo_alvo)),
        "muda_controle": float(np.mean(prever(modelo, X_controle) != original)),
    }


# ----------------------------------------------------------------------------
# Prontas
# ----------------------------------------------------------------------------
def fracao_no_treino(X_treino, X_teste) -> float:
    """Fração das sequências de teste que aparecem idênticas no treino."""
    vistas = {bytes(np.asarray(x, dtype=np.int8)) for x in X_treino}
    return float(np.mean([bytes(np.asarray(x, dtype=np.int8)) in vistas for x in X_teste]))


def concordancia(pred_a, pred_b) -> float:
    """Fração das sequências em que duas regras dão a mesma resposta."""
    return float(np.mean(np.asarray(pred_a) == np.asarray(pred_b)))


@torch.no_grad()
def atencao_no_alvo(modelo, X, p, gap: int) -> np.ndarray:
    """Peso médio que a consulta do M dá à posição do alvo.

    Devolve um array (n_camadas, n_cabecas). 1/T seria atenção espalhada por igual.
    """
    X = torch.as_tensor(np.asarray(X), dtype=torch.long)
    p = torch.as_tensor(np.asarray(p))
    _, mapas = modelo(X, devolver_atencao=True)
    linhas = torch.arange(len(X))
    out = []
    for pesos in mapas:  # (n, h, T, T)
        out.append(pesos[linhas, :, p, p - gap].mean(dim=0).numpy())
    return np.stack(out)


@torch.no_grad()
def mapa_do_m(modelo, x, p) -> np.ndarray:
    """Para uma sequência, os pesos da consulta do M: array (n_camadas, n_cabecas, T)."""
    X = torch.as_tensor(np.asarray(x)[None], dtype=torch.long)
    _, mapas = modelo(X, devolver_atencao=True)
    return np.stack([pesos[0, :, int(p), :].numpy() for pesos in mapas])
