"""abM: dados, variante da matrícula, RNN de comparação e treino.

Este arquivo vem pronto. Não altere: o corrigir.py refaz os seus dados a partir
da sua matrícula usando exatamente estas funções.

O problema
----------
Uma sequência de símbolos (a, b, c, d, conforme a variante) tem um M numa
posição sorteada. A resposta é o símbolo que está `gap` posições antes do M.

    gap = 2:   b a a b M a b a   ->  a   (posições 4 - 2 = 2)
               0 1 2 3 4 5 6 7
"""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn as nn

SIMBOLOS = "abcd"

# Hiperparâmetros fixos da ponderada (não altere).
COMPRIMENTO = 16
COMPRIMENTO_LONGO = 40
N_TREINO = 8000
N_TESTE = 2000
CORTE_POSICOES = 11  # no experimento de posições não vistas, o treino só tem M antes desta posição


# ----------------------------------------------------------------------------
# Variante
# ----------------------------------------------------------------------------
def variante(matricula) -> dict:
    """Converte a matrícula em gap (2 a 6), número de símbolos k (2 a 4) e semente."""
    digitos = re.sub(r"\D", "", str(matricula))
    if not digitos:
        raise ValueError("A matrícula precisa ter dígitos.")
    n = int(digitos)
    return {
        "matricula": digitos,
        "gap": 2 + n % 5,
        "k": 2 + (n // 5) % 3,
        "semente": n % 1_000_003,
    }


def id_m(k: int) -> int:
    """Os símbolos são 0..k-1; o M é o id k. O vocabulário tem k + 1 ids."""
    return k


def para_texto(x, k: int) -> str:
    return "".join("M" if int(t) == k else SIMBOLOS[int(t)] for t in x)


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------
def gerar(n: int, comprimento: int, gap: int, k: int, rng: np.random.Generator,
          posicoes_m=None):
    """Gera n sequências.

    Devolve X (n, comprimento) com ids, y (n,) com a resposta e p (n,) com a
    posição do M. Se `posicoes_m` for dado, o M só aparece nessas posições.
    """
    if posicoes_m is None:
        posicoes_m = range(gap, comprimento)
    posicoes_m = np.asarray(list(posicoes_m))
    if posicoes_m.min() < gap or posicoes_m.max() >= comprimento:
        raise ValueError("Posição do M fora do intervalo válido.")
    X = rng.integers(0, k, size=(n, comprimento))
    p = rng.choice(posicoes_m, size=n)
    linhas = np.arange(n)
    X[linhas, p] = id_m(k)
    y = X[linhas, p - gap].copy()
    return X, y, p


def conjuntos(matricula) -> dict:
    """Todos os conjuntos de dados da ponderada, sempre na mesma ordem de sorteio."""
    v = variante(matricula)
    gap, k = v["gap"], v["k"]
    rng = np.random.default_rng(v["semente"])
    d = {"variante": v}
    d["treino"] = gerar(N_TREINO, COMPRIMENTO, gap, k, rng)
    d["teste"] = gerar(N_TESTE, COMPRIMENTO, gap, k, rng)
    vistas = range(gap, CORTE_POSICOES)
    nao_vistas = range(CORTE_POSICOES, COMPRIMENTO)
    d["treino_vistas"] = gerar(N_TREINO, COMPRIMENTO, gap, k, rng, vistas)
    d["teste_vistas"] = gerar(N_TESTE, COMPRIMENTO, gap, k, rng, vistas)
    d["teste_nao_vistas"] = gerar(N_TESTE, COMPRIMENTO, gap, k, rng, nao_vistas)
    d["treino_longo"] = gerar(N_TREINO, COMPRIMENTO_LONGO, gap, k, rng)
    d["teste_longo"] = gerar(N_TESTE, COMPRIMENTO_LONGO, gap, k, rng)
    return d


def distancia_ao_fim(p, gap: int, comprimento: int):
    """Quantos passos a RNN precisa carregar a resposta: do alvo até o último símbolo."""
    return (comprimento - 1) - (np.asarray(p) - gap)


# ----------------------------------------------------------------------------
# RNN de comparação (a da aula de RNN)
# ----------------------------------------------------------------------------
class RNNAbM(nn.Module):
    """Lê a sequência inteira, da esquerda para a direita, e responde no último passo.

    tipo = "rnn"  -> RNN simples (tanh)
    tipo = "lstm" -> LSTM
    """

    def __init__(self, vocab: int, n_classes: int, d_embedding: int = 32,
                 d_oculto: int = 64, tipo: str = "lstm"):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_embedding)
        classe = {"rnn": nn.RNN, "lstm": nn.LSTM}[tipo]
        self.rnn = classe(d_embedding, d_oculto, batch_first=True)
        self.saida = nn.Linear(d_oculto, n_classes)

    def forward(self, x):
        h, _ = self.rnn(self.embedding(x))
        return self.saida(h[:, -1])


# ----------------------------------------------------------------------------
# Treino e avaliação
# ----------------------------------------------------------------------------
def contar_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def treinar(modelo: nn.Module, X, y, epocas: int = 30, lr: float = 3e-3,
            tamanho_lote: int = 128, semente: int = 0, verbose: bool = False):
    """Treina com Adam e entropia cruzada. Devolve a perda média de cada época."""
    torch.manual_seed(semente)
    g = torch.Generator().manual_seed(semente)
    X = torch.as_tensor(X, dtype=torch.long)
    y = torch.as_tensor(y, dtype=torch.long)
    otim = torch.optim.Adam(modelo.parameters(), lr=lr)
    perda_fn = nn.CrossEntropyLoss()
    historico = []
    modelo.train()
    for epoca in range(epocas):
        ordem = torch.randperm(len(X), generator=g)
        total = 0.0
        for i in range(0, len(X), tamanho_lote):
            idx = ordem[i:i + tamanho_lote]
            otim.zero_grad()
            perda = perda_fn(modelo(X[idx]), y[idx])
            perda.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otim.step()
            total += perda.item() * len(idx)
        historico.append(total / len(X))
        if verbose:
            print(f"época {epoca + 1:2d}  perda {historico[-1]:.4f}")
    modelo.eval()
    return historico


@torch.no_grad()
def prever(modelo: nn.Module, X, tamanho_lote: int = 512) -> np.ndarray:
    modelo.eval()
    X = torch.as_tensor(X, dtype=torch.long)
    saidas = [modelo(X[i:i + tamanho_lote]).argmax(-1) for i in range(0, len(X), tamanho_lote)]
    return torch.cat(saidas).numpy()


def acuracia(pred, y) -> float:
    return float(np.mean(np.asarray(pred) == np.asarray(y)))


def acuracia_por_grupo(pred, y, grupos, limites) -> dict:
    """Acurácia em faixas de `grupos`: limites [0, 5, 10] -> faixas "0-4", "5-9", "10+"."""
    pred, y, grupos = map(np.asarray, (pred, y, grupos))
    out = {}
    for i, ini in enumerate(limites):
        fim = limites[i + 1] if i + 1 < len(limites) else None
        sel = grupos >= ini if fim is None else (grupos >= ini) & (grupos < fim)
        nome = f"{ini}+" if fim is None else f"{ini}-{fim - 1}"
        out[nome] = round(acuracia(pred[sel], y[sel]), 4) if sel.any() else None
    return out
