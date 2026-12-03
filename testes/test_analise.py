import numpy as np
import torch
import torch.nn as nn

import abm
import analise
from analise import posicao_de_controle, regra_da_maioria


def test_maioria_exemplos():
    X = np.array([
        [0, 1, 1, 2, 0, 1],
        [0, 1, 2, 1, 0, 0],
        [1, 1, 2, 0, 0, 1],
    ])
    assert regra_da_maioria(X, 2).tolist() == [1, 0, 1]


def test_maioria_ignora_o_m():
    # k = 2: o M (id 2) aparece uma vez, mas não pode ser resposta
    X = np.array([[2, 1, 0, 1]])
    assert regra_da_maioria(X, 2).tolist() == [1]


def test_maioria_empate_menor_id():
    X = np.array([
        [0, 1, 3, 1, 0],        # k = 3: empate entre 0 e 1
        [2, 1, 3, 2, 1],        # empate entre 1 e 2
        [2, 2, 3, 0, 1],        # 2 ganha
    ])
    assert regra_da_maioria(X, 3).tolist() == [0, 1, 2]


def test_maioria_forma():
    rng = np.random.default_rng(0)
    X, _, _ = abm.gerar(50, 16, 3, 4, rng)
    r = regra_da_maioria(X, 4)
    assert r.shape == (50,)
    assert set(np.unique(r)) <= {0, 1, 2, 3}


class Oraculo(nn.Module):
    """Responde exatamente o símbolo gap posições antes do M."""

    def __init__(self, k, gap):
        super().__init__()
        self.k, self.gap = k, gap

    def forward(self, x):
        p = (x == self.k).float().argmax(1)
        alvo = x[torch.arange(len(x)), p - self.gap]
        return nn.functional.one_hot(alvo, self.k).float()


class Constante(nn.Module):
    def __init__(self, k, c):
        super().__init__()
        self.k, self.c = k, c

    def forward(self, x):
        out = torch.zeros(len(x), self.k)
        out[:, self.c] = 1.0
        return out


class OlhaOVizinho(nn.Module):
    """Responde o símbolo do controle (a posição antes do alvo)."""

    def __init__(self, k, gap):
        super().__init__()
        self.k, self.gap = k, gap

    def forward(self, x):
        p = (x == self.k).float().argmax(1).numpy()
        c = torch.as_tensor(posicao_de_controle(p, self.gap))
        return nn.functional.one_hot(x[torch.arange(len(x)), c], self.k).float()


def dados(k=3, gap=3):
    rng = np.random.default_rng(1)
    return abm.gerar(400, 12, gap, k, rng)


def test_troca_oraculo():
    k, gap = 3, 3
    X, _, p = dados(k, gap)
    r = analise.teste_de_troca(Oraculo(k, gap), X, p, gap, k)
    assert r["segue_troca"] == 1.0
    assert r["muda_controle"] == 0.0


def test_troca_constante():
    k, gap = 3, 3
    X, _, p = dados(k, gap)
    r = analise.teste_de_troca(Constante(k, 1), X, p, gap, k)
    novo = (X[np.arange(len(X)), p - gap] + 1) % k
    assert abs(r["segue_troca"] - np.mean(novo == 1)) < 1e-9
    assert r["muda_controle"] == 0.0


def test_troca_olha_o_vizinho():
    k, gap = 3, 3
    X, _, p = dados(k, gap)
    r = analise.teste_de_troca(OlhaOVizinho(k, gap), X, p, gap, k)
    assert r["muda_controle"] == 1.0


def test_troca_nao_altera_x():
    k, gap = 3, 3
    X, _, p = dados(k, gap)
    copia = X.copy()
    analise.teste_de_troca(Oraculo(k, gap), X, p, gap, k)
    assert np.array_equal(X, copia)
