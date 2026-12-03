import ast
import math
import pathlib

import numpy as np
import pytest
import torch

import abm
from modelo import AtencaoMultiCabeca, BlocoEncoder, TransformerAbM, codificacao_posicional

RAIZ = pathlib.Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------
# Proibidos
# ----------------------------------------------------------------------------
def test_nao_usa_atencao_pronta():
    proibidos = {"MultiheadAttention", "TransformerEncoder", "TransformerEncoderLayer",
                 "scaled_dot_product_attention", "Transformer"}
    arvore = ast.parse((RAIZ / "modelo.py").read_text(encoding="utf-8"))
    usados = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Attribute) and no.attr in proibidos:
            usados.add(no.attr)
        if isinstance(no, ast.Name) and no.id in proibidos:
            usados.add(no.id)
        if isinstance(no, ast.alias) and no.name.split(".")[-1] in proibidos:
            usados.add(no.name)
    assert not usados, f"modelo.py usa o que é proibido: {sorted(usados)}"


# ----------------------------------------------------------------------------
# Codificação de posição
# ----------------------------------------------------------------------------
def test_posicao_forma_e_posicao_zero():
    pe = codificacao_posicional(10, 8)
    assert tuple(pe.shape) == (10, 8)
    esperado = torch.tensor([0.0, 1.0] * 4)
    assert torch.allclose(pe[0], esperado, atol=1e-6)


def test_posicao_valores():
    d = 16
    pe = codificacao_posicional(50, d)
    for pos in (1, 7, 49):
        for i in (0, 3, 7):
            ang = pos / (10000 ** (2 * i / d))
            assert pe[pos, 2 * i].item() == pytest.approx(math.sin(ang), abs=1e-5)
            assert pe[pos, 2 * i + 1].item() == pytest.approx(math.cos(ang), abs=1e-5)


# ----------------------------------------------------------------------------
# Atenção
# ----------------------------------------------------------------------------
def referencia_atencao(att, x):
    lote, T, d = x.shape
    h, dh = att.n_cabecas, att.d_cabeca
    q = att.Wq(x).view(lote, T, h, dh)
    k = att.Wk(x).view(lote, T, h, dh)
    v = att.Wv(x).view(lote, T, h, dh)
    notas = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dh)
    pesos = notas.softmax(-1)
    y = torch.einsum("bhij,bjhd->bihd", pesos, v).reshape(lote, T, d)
    return att.Wo(y), pesos


def test_atencao_formas_e_pesos():
    torch.manual_seed(0)
    att = AtencaoMultiCabeca(12, 3)
    x = torch.randn(4, 7, 12)
    y, pesos = att(x)
    assert tuple(y.shape) == (4, 7, 12)
    assert tuple(pesos.shape) == (4, 3, 7, 7)
    assert torch.allclose(pesos.sum(-1), torch.ones(4, 3, 7), atol=1e-5)
    assert (pesos >= 0).all()


def test_atencao_bate_com_a_referencia():
    torch.manual_seed(1)
    att = AtencaoMultiCabeca(16, 4)
    x = torch.randn(3, 9, 16)
    y, pesos = att(x)
    y_ref, pesos_ref = referencia_atencao(att, x)
    assert torch.allclose(pesos, pesos_ref, atol=1e-5), "pesos diferentes da conta esperada"
    assert torch.allclose(y, y_ref, atol=1e-5), "saída diferente da conta esperada"


def test_atencao_cabecas_sao_independentes():
    """Mexer nos pesos de Wq de uma cabeça só muda os pesos dessa cabeça."""
    torch.manual_seed(2)
    att = AtencaoMultiCabeca(8, 2)
    x = torch.randn(2, 5, 8)
    _, antes = att(x)
    with torch.no_grad():
        att.Wq.weight[4:] += torch.randn(4, 8)  # linhas da cabeça 1
    _, depois = att(x)
    assert torch.allclose(antes[:, 0], depois[:, 0], atol=1e-6)
    assert not torch.allclose(antes[:, 1], depois[:, 1], atol=1e-4)


# ----------------------------------------------------------------------------
# Bloco do encoder
# ----------------------------------------------------------------------------
def test_bloco_formas():
    torch.manual_seed(3)
    bloco = BlocoEncoder(16, 2, 32)
    x = torch.randn(2, 6, 16)
    y, pesos = bloco(x)
    assert tuple(y.shape) == (2, 6, 16)
    assert tuple(pesos.shape) == (2, 2, 6, 6)


def test_bloco_tem_residuos():
    """Com as saídas da atenção e do feed-forward zeradas, o bloco devolve a entrada."""
    torch.manual_seed(4)
    bloco = BlocoEncoder(16, 2, 32)
    with torch.no_grad():
        for camada in (bloco.atencao.Wo, bloco.ff[2]):
            camada.weight.zero_()
            camada.bias.zero_()
    x = torch.randn(2, 6, 16)
    y, _ = bloco(x)
    assert torch.allclose(y, x, atol=1e-6)


def test_bloco_pre_normalizacao():
    """A atenção recebe norm1(x), não x: escalar x não muda os pesos de atenção."""
    torch.manual_seed(5)
    bloco = BlocoEncoder(16, 2, 32)
    x = torch.randn(2, 6, 16)
    _, p1 = bloco(x)
    _, p2 = bloco(10 * x)
    assert torch.allclose(p1, p2, atol=1e-4)


# ----------------------------------------------------------------------------
# Modelo completo
# ----------------------------------------------------------------------------
def test_sem_posicao_nao_ve_a_ordem():
    """Sem posição, embaralhar a sequência (o M junto) não muda a resposta."""
    torch.manual_seed(6)
    k = 3
    modelo = TransformerAbM(k + 1, k, abm.id_m(k), escala_posicao=0.0).eval()
    x = torch.tensor([[0, 1, 2, 3, 1, 0, 2, 2]])
    perm = torch.tensor([[5, 3, 0, 7, 1, 6, 2, 4]])
    with torch.no_grad():
        a = modelo(x)
        b = modelo(x[:, perm[0]])
    assert torch.allclose(a, b, atol=1e-5)


def test_com_posicao_ve_a_ordem():
    torch.manual_seed(7)
    k = 3
    modelo = TransformerAbM(k + 1, k, abm.id_m(k), escala_posicao=1.0).eval()
    x = torch.tensor([[0, 1, 2, 3, 1, 0, 2, 2]])
    perm = torch.tensor([5, 3, 0, 7, 1, 6, 2, 4])
    with torch.no_grad():
        assert not torch.allclose(modelo(x), modelo(x[:, perm]), atol=1e-4)


def test_aprende_um_abm_pequeno():
    """Treino curto num abM fácil (gap 2, 2 símbolos, 8 posições): acima de 90%."""
    rng = np.random.default_rng(0)
    k, gap = 2, 2
    X, y, _ = abm.gerar(3000, 8, gap, k, rng)
    Xt, yt, _ = abm.gerar(500, 8, gap, k, rng)
    torch.manual_seed(0)
    modelo = TransformerAbM(k + 1, k, abm.id_m(k), d_modelo=32, n_cabecas=2, n_camadas=2, d_ff=64)
    abm.treinar(modelo, X, y, epocas=15, semente=0)
    assert abm.acuracia(abm.prever(modelo, Xt), yt) > 0.9
