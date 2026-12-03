"""Experimentos complementares para o caderno com token de leitura."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import abm
from analise import concordancia, posicao_de_controle, regra_da_maioria
from modelo import TransformerAbM


def acrescentar_leitura(x, id_leitura):
    return torch.cat((x, x.new_full((len(x), 1), id_leitura)), dim=1)


class TransformerComLeitura(TransformerAbM):
    def __init__(self, k, hp, seed, escala=1.0, escalar=False):
        super().__init__(
            k + 2, k, abm.id_m(k), d_modelo=hp["d_modelo"],
            n_cabecas=hp["n_cabecas"], n_camadas=hp["n_camadas"],
            d_ff=hp["d_ff"], escala_posicao=escala,
        )
        self.id_leitura = k + 1
        self.escalar = escalar
        if escalar:
            self.embedding = nn.Linear(1, hp["d_modelo"])
        gerador = torch.Generator().manual_seed(seed)
        self.pe = torch.randn(self.pe.shape, generator=gerador)

    def forward(self, x, devolver_atencao=False):
        x = acrescentar_leitura(x, self.id_leitura)
        entrada = (x.float() + 1).unsqueeze(-1) if self.escalar else x
        h = self.embedding(entrada) + self.escala_posicao * self.pe[:x.shape[1]]
        mapas = []
        for bloco in self.blocos:
            h, pesos = bloco(h)
            mapas.append(pesos)
        logits = self.saida(self.norm(h[:, -1]))
        return (logits, mapas) if devolver_atencao else logits


class RNNComLeitura(abm.RNNAbM):
    def __init__(self, k, hp):
        super().__init__(
            k + 2, k, d_embedding=hp["d_modelo"],
            d_oculto=hp["rnn_d_oculto"], tipo="rnn",
        )
        self.id_leitura = k + 1

    def forward(self, x):
        return super().forward(acrescentar_leitura(x, self.id_leitura))


def sem_repeticao(x_treino, x_teste):
    vistos = {tuple(linha) for linha in x_treino.tolist()}
    return np.array([tuple(linha) not in vistos for linha in x_teste.tolist()])


def troca(modelo, x, p, gap, k, original):
    linhas = np.arange(len(x))
    alvo = p - gap
    controle = posicao_de_controle(p, gap)
    x_alvo = x.copy()
    x_controle = x.copy()
    x_alvo[linhas, alvo] = (x[linhas, alvo] + 1) % k
    x_controle[linhas, controle] = (x[linhas, controle] + 1) % k
    previsao_alvo = abm.prever(modelo, x_alvo)
    previsao_controle = abm.prever(modelo, x_controle)
    return {
        "muda_alvo": float((previsao_alvo != original).mean()),
        "segue_alvo": float((previsao_alvo == x_alvo[linhas, alvo]).mean()),
        "muda_controle": float((previsao_controle != original).mean()),
    }


@torch.inference_mode()
def atencao_media(modelo, x, p, gap):
    somas = None
    for inicio in range(0, len(x), 256):
        x_lote = torch.as_tensor(x[inicio:inicio + 256])
        pos_m = torch.as_tensor(p[inicio:inicio + 256])
        linhas = torch.arange(len(x_lote))
        _, mapas = modelo(x_lote, devolver_atencao=True)
        lote = torch.stack([
            torch.stack([
                pesos[linhas, :, pos_m, pos_m - gap].sum(0),
                pesos[linhas, :, -1, pos_m].sum(0),
                pesos[linhas, :, -1, pos_m - gap].sum(0),
            ])
            for pesos in mapas
        ])
        somas = lote if somas is None else somas + lote
    return {
        nome: (somas[:, coluna] / len(x)).tolist()
        for coluna, nome in enumerate(("m_para_alvo", "leitura_para_m", "leitura_para_alvo"))
    }


def avaliar_semente(seed, dados, hp, sem_rep, maioria):
    v = dados["variante"]
    k, gap = v["k"], v["gap"]
    x, y, _ = dados["treino"]
    xt, yt, pt = dados["teste"]
    xl, yl, _ = dados["treino_longo"]
    xlt, ylt, plt = dados["teste_longo"]

    def treinar(nome, *, transformer=True, escala=1.0, escalar=False, treino=(x, y)):
        torch.manual_seed(seed)
        modelo = (
            TransformerComLeitura(k, hp, seed, escala=escala, escalar=escalar)
            if transformer else RNNComLeitura(k, hp)
        )
        print(f"Seed {seed} · {nome}", flush=True)
        abm.treinar(
            modelo, *treino, epocas=hp["epocas"], lr=hp["lr"],
            tamanho_lote=hp["tamanho_lote"], semente=seed,
        )
        return modelo

    tf = treinar("Transformer completo")
    pred = abm.prever(tf, xt)
    rnn = treinar("RNN completa", transformer=False)
    pred_rnn = abm.prever(rnn, xt)
    sem_pos = treinar("Transformer sem posição", escala=0.0)
    pred_sem_pos = abm.prever(sem_pos, xt)
    escala_fraca = treinar("Transformer com escala 0,1", escala=0.1)
    escalar = treinar("Transformer com entrada escalar", escalar=True)

    xv, yv, _ = dados["treino_vistas"]
    vistas = treinar("Treino restrito a posições vistas", treino=(xv, yv))
    xa, ya, _ = dados["teste_vistas"]
    xb, yb, _ = dados["teste_nao_vistas"]

    tf_longo = treinar("Transformer com 40 posições", treino=(xl, yl))
    rnn_longa = treinar("RNN com 40 posições", transformer=False, treino=(xl, yl))
    pred_rnn_longa = abm.prever(rnn_longa, xlt)
    distancias = abm.distancia_ao_fim(plt, gap, xlt.shape[1]) + 1
    ordem = np.argsort(distancias, kind="stable")
    perto, longe = np.split(ordem, [len(ordem) // 2])

    return {
        "transformer": {
            "acc": abm.acuracia(pred, yt),
            "acc_sem_repeticao": abm.acuracia(pred[sem_rep], yt[sem_rep]),
            "parametros": abm.contar_parametros(tf),
        },
        "rnn": {
            "acc": abm.acuracia(pred_rnn, yt),
            "acc_sem_repeticao": abm.acuracia(pred_rnn[sem_rep], yt[sem_rep]),
            "parametros": abm.contar_parametros(rnn),
        },
        "sem_posicao": {
            "acc": abm.acuracia(pred_sem_pos, yt),
            "concordancia_maioria": concordancia(pred_sem_pos, maioria),
        },
        "escala_0_1": abm.acuracia(abm.prever(escala_fraca, xt), yt),
        "entrada_escalar": abm.acuracia(abm.prever(escalar, xt), yt),
        "posicoes": {
            "vistas": abm.acuracia(abm.prever(vistas, xa), ya),
            "novas": abm.acuracia(abm.prever(vistas, xb), yb),
        },
        "atencao": atencao_media(tf, xt, pt, gap),
        "troca": troca(tf, xt, pt, gap, k, pred),
        "longo": {
            "transformer": abm.acuracia(abm.prever(tf_longo, xlt), ylt),
            "rnn": abm.acuracia(pred_rnn_longa, ylt),
            "rnn_perto": abm.acuracia(pred_rnn_longa[perto], ylt[perto]),
            "rnn_longe": abm.acuracia(pred_rnn_longa[longe], ylt[longe]),
            "n_perto": len(perto),
            "n_longe": len(longe),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pasta = Path(__file__).resolve().parent
    parser.add_argument("--base", type=Path, default=pasta / "resultados.json")
    parser.add_argument("--saida", type=Path, default=pasta / "resultados_caderno.json")
    args = parser.parse_args()
    base = json.loads(args.base.read_text(encoding="utf-8"))
    dados = abm.conjuntos(base["matricula"])
    hp = base["hiperparametros"]
    x, _, _ = dados["treino"]
    xt, yt, _ = dados["teste"]
    maioria = regra_da_maioria(xt, dados["variante"]["k"])
    sem_rep = sem_repeticao(x, xt)
    if not sem_rep.any():
        raise ValueError("O conjunto de teste não tem sequências inéditas.")

    inicio = time.monotonic()
    r = {
        "variante": dados["variante"],
        "protocolo": {
            "seeds": [0, 1, 2],
            "dados": "Mesmos dados e hiperparâmetros do notebook oficial",
            "posicao": "Tabela gaussiana fixa por seed, partilhada entre condições",
            "leitura": "Token dedicado acrescentado no fim para Transformer e RNN",
            "escalar": "ID começando em 1 com projeção afim compartilhada",
            "controle": "Vizinho do alvo, pela mesma regra do notebook oficial",
            "metades": "Ordenação por distância crescente; empates na ordem do conjunto de teste",
            "corte_posicao": abm.CORTE_POSICOES,
            "hiperparametros": hp,
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
        },
        "dados": {
            "comprimento": xt.shape[1],
            "n_teste": len(xt),
            "n_teste_sem_repeticao": int(sem_rep.sum()),
            "fracao_no_treino": float(1 - sem_rep.mean()),
            "maioria": abm.acuracia(maioria, yt),
            "atencao_uniforme": 1 / (xt.shape[1] + 1),
        },
        "seeds": {},
    }
    for seed in r["protocolo"]["seeds"]:
        r["seeds"][str(seed)] = avaliar_semente(seed, dados, hp, sem_rep, maioria)
        print(f"Seed {seed} concluída em {time.monotonic() - inicio:.1f}s acumulados.", flush=True)
        r["segundos"] = round(time.monotonic() - inicio, 1)
        temporario = args.saida.with_suffix(".tmp")
        temporario.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporario.replace(args.saida)


if __name__ == "__main__":
    main()
