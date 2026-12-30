<p align="right"><a href="README.md">English</a> · <b>Português (Brasil)</b> · <a href="README.de.md">Deutsch</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/lockup-dark.svg">
    <img src="docs/logo/lockup.svg" alt="cudaintosh" width="460">
  </picture>
</p>

**A CUDA nunca chegou ao Macintosh. Então a gente escreveu uns kernels por conta própria.**

O cudaintosh é um conjunto de kernels Metal escritos à mão para treinar modelos PyTorch em Macs com Apple Silicon,
ligados com uma linha: atenção em blocos ("flash") que nunca guarda a matriz T x T, linear + cross-entropy fundidos
que nunca guardam os logits, RMSNorm, SwiGLU e RoPE fundidos, e um passo de AdamW numa passada só. Funciona em
modelos do Hugging Face (Llama/SmolLM2, Qwen2, Qwen3, Mistral, GPT-2) e nos seus. Sem compilar C++, sem Xcode, sem
sair do PyTorch.

[![tests](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml/badge.svg)](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

```python
import cudaintosh
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").to("mps")
cudaintosh.optimize(model)                              # mostra o que trocou
opt = cudaintosh.AdamW(model.parameters(), lr=3e-4)     # substitui o torch.optim.AdamW direto

loss = model(input_ids=ids, labels=ids).loss            # treine como sempre
loss.backward(); opt.step(); opt.zero_grad()
```

> **Status: v2, no começo e sem exagero.** Medido num MacBook Air M2, contra o PyTorch 2.16 no `mps`, forward +
> backward: os kernels de atenção são **2,0x a 2,2x mais rápidos que o SDPA do PyTorch** com head dim 64 (contexto de
> 1024 a 4096), a loss fundida é **2,7x mais rápida e mantém 110 a 130 MB vivos em vez de 192 a 1.536 MB**, e RMSNorm,
> RoPE, SwiGLU e AdamW ficam de 1,4x a 5,5x mais rápidos sozinhos. O único número de ponta a ponta medido até agora é
> da v1: **1,10x num passo de treino completo de um GPT de 10,8M de parâmetros**. Os números de ponta a ponta da v2 no
> SmolLM2, no GPT-2 e no Qwen2.5 estão **pendentes**: o Mac em que eles rodaram ficou com o desempenho limitado pelo
> calor durante horas, e número medido assim não entra aqui. Um comando reproduz tudo (veja
> [Ponta a ponta](#ponta-a-ponta-pendente)).

## Instalação

Você precisa de um Mac com Apple Silicon (M1 ou mais novo), Python 3.10+ e PyTorch 2.6+ (desenvolvido no macOS 26.3
com PyTorch 2.16.0); para modelos do Hugging Face, transformers 5 (desenvolvido com o 5.27.1).

```sh
pip install "cudaintosh[hf] @ git+https://github.com/matheussantosr/cudaintosh"
```

A partir do código, com MLX para o benchmark comparativo da v1 e pytest para os testes:

```sh
git clone https://github.com/matheussantosr/cudaintosh && cd cudaintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[hf,mlx,dev]"
```

## O que o `optimize` troca

`cudaintosh.optimize(model)` altera o modelo no lugar e devolve o mesmo objeto. Num modelo do Hugging Face ele mostra
um relatório como este; `cudaintosh.report(model)` mostra de novo a qualquer momento, com o que caiu no PyTorch e por
quê.

```
cudaintosh: active (attn_implementation 'sdpa' -> 'cudaintosh', fused loss, RMSNorm, SwiGLU, RoPE)
  replaced attention -> blocked Metal attention (transformers attention backend) in 30 layers
  replaced lm_head + cross-entropy -> fused linear cross-entropy (logits never stored) in the output layer
  replaced RMSNorm -> Metal RMSNorm in 61 norms
  replaced MLP silu(gate) * up -> Metal SwiGLU in 30 MLPs
  replaced rotary embeddings (apply_rotary_pos_emb) -> Metal RoPE in all layers
```

| parte | Llama, SmolLM2, Qwen2, Qwen3, Mistral | GPT-2 | outros modelos do transformers | seu próprio modelo |
|---|---|---|---|---|
| atenção: kernels em blocos, memória cresce com T, não com T² | sim (head dim 32, 64, 80, 96; head dim 128 fica no SDPA, veja abaixo) | sim | sim, se o modelo aceita os backends de atenção do transformers | `F.scaled_dot_product_attention(..., is_causal=True)`; o padrão de softmax mascarado do nanoGPT recebe o softmax fundido da v1 |
| loss: lm_head + cross-entropy fundidos, logits nunca guardados | sim | sim | não | `cudaintosh.ops.linear_cross_entropy` |
| RMSNorm | sim | - | não | `cudaintosh.ops.rms_norm` |
| SwiGLU (`silu(gate) * up`) | sim | - | não | `cudaintosh.ops.swiglu` |
| RoPE | sim | - | não | `cudaintosh.ops.apply_rope` |
| GELU | - | o GELU tanh do PyTorch num kernel só, em vez de oito ops | não | `nn.GELU` / `F.gelu` (kernel da v1) |
| otimizador | `cudaintosh.AdamW` para qualquer modelo, no lugar do `torch.optim.AdamW` (sem `amsgrad` e sem `maximize`) | | | |

Cada troca confere as entradas na hora de rodar e volta para o código original do PyTorch quando elas não servem;
então um encaixe errado custa velocidade, não correção. Caem no PyTorch: tensores fora do `mps` ou fora de
float32/float16/bfloat16, dropout de atenção durante o treino (ponha 0.0; o GPT-2 vem com ele ligado), camadas de
janela deslizante, soft-capping dos logits, attention sinks, ALiBi e outros vieses de posição, atenção não causal
(encoders, cross-attention), máscaras 4-d customizadas e sequências empacotadas, `output_attentions=True`. Máscaras
de padding vindas do `attention_mask` funcionam, e geração com KV cache também. Nas chamadas de treino com `labels`,
a loss fundida devolve `logits=None`, porque ela nunca monta os logits; chamadas sem labels (geração, avaliação) não
mudam. Cada parte pode ser desligada: `cudaintosh.optimize(model, loss=False, norm=False, mlp=False, rope=False,
attention=False)`.

Não é um modelo do Hugging Face? A mesma chamada procura os padrões no grafo do seu modelo (ela captura o `forward`
com o TorchDynamo e roda o resultado como PyTorch eager normal), ou você chama as ops direto:

```python
import cudaintosh.ops as cops

y = cops.attention(q, k, v, causal=True)                        # (batch, heads, T, head_dim); nunca guarda T x T
loss = cops.linear_cross_entropy(h, lm_head.weight, labels)     # nunca guarda os logits (tokens, vocabulário)
y = cops.rms_norm(x, weight, eps=1e-6)
y = cops.swiglu(gate, up)                                       # silu(gate) * up
q, k = cops.apply_rope(q, k, cos, sin)                          # como o apply_rotary_pos_emb do transformers
```

Elas rodam o kernel Metal em tensores no `mps` e PyTorch puro em qualquer outro lugar, com autograd nos dois casos.

## Resultados

Todos os números vêm de uma máquina só: **MacBook Air M2 (GPU de 8 núcleos, 16 GB, sem ventoinha), macOS 26.3,
Python 3.12.13, PyTorch 2.16.0, transformers 5.27.1**, medidos na data de cada tabela. Um Air sem ventoinha fica mais
lento quando esquenta, então cada linha traz o nível de pressão térmica do macOS em que foi medida ("nominal" é frio;
"moderate" quer dizer que o sistema já começou a administrar o calor; "heavy" quer dizer limitado pelo calor, e esses
tempos ficam de fora). Os tempos das ops alternam PyTorch e cudaintosh em rodadas, então uma mudança de temperatura
afeta os dois igual; a razão entre eles é o número confiável.

### Atenção (forward + backward)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-float32-dark.svg">
  <img alt="Atenção causal, forward e backward, cudaintosh contra o SDPA do PyTorch, float32: 1,75x a 2,19x com head dim 64, 0,90x a 1,02x com head dim 128." src="docs/images/attention-float32-light.svg">
</picture>

Causal, batch 1, `python -m cudaintosh.opbench attention`, 30/12/2026, todas as linhas "nominal". Head dim 64 é o
formato do SmolLM2-135M (9 cabeças de query, 3 de key/value); head dim 128 usa 8 cabeças.

| contexto | head dim 64, float32: SDPA / cudaintosh | bfloat16 | head dim 128, float32 | bfloat16 |
|---:|---:|---:|---:|---:|
| 512 | 2,22 / 1,27 ms, **1,75x** | 2,41 / 1,31 ms, **1,84x** | 2,87 / 3,21 ms, 0,90x | 3,26 / 3,23 ms, 1,01x |
| 1.024 | 8,17 / 4,12 ms, **1,98x** | 8,62 / 4,37 ms, **1,97x** | 10,78 / 11,24 ms, 0,96x | 11,73 / 11,53 ms, 1,02x |
| 2.048 | 33,16 / 15,16 ms, **2,19x** | 35,10 / 16,20 ms, **2,17x** | 43,63 / 42,89 ms, 1,02x | 44,52 / 44,45 ms, 1,00x |
| 4.096 | 125,54 / 60,70 ms, **2,07x** | 127,78 / 60,67 ms, **2,11x** | 168,24 / 175,21 ms, 0,96x | 158,78 / 171,78 ms, 0,92x |

Com head dim 128 os kernels não são mais rápidos que o SDPA, então o `optimize()` mantém o SDPA nesses modelos por
padrão (`attention=True` usa os kernels mesmo assim, o que ainda economiza memória). Em contexto longo, a economia de
memória é o ponto mais importante: o SDPA do PyTorch no `mps` materializa a matriz de scores (cabeças, T, T), que com
8.192 tokens dá 2,25 GiB por camada no SmolLM2; os kernels em blocos guardam um número por linha de query.

### Linear + cross-entropy fundidos (forward + backward)

lm_head + loss nos tamanhos do SmolLM2 (hidden 576, vocabulário de 49.152), float32,
`python -m cudaintosh.opbench loss`, 30/12/2026. "Mantido" é a memória ainda alocada depois do forward, ou seja, o
que a loss segura para o backward.

| tokens | PyTorch | cudaintosh | ganho | PyTorch mantém | cudaintosh mantém | térmico |
|---:|---:|---:|---:|---:|---:|---|
| 1.024 | 347,7 ms | 125,8 ms | **2,76x** | 192 MB | 110 MB | nominal |
| 2.048 | 659,1 ms | 244,3 ms | **2,70x** | 384 MB | 113 MB | nominal |
| 4.096 | - | - | - | 768 MB | 117 MB | heavy (tempos de fora) |
| 8.192 | - | - | - | 1.536 MB | 126 MB | heavy (tempos de fora) |

As colunas de memória não dependem da temperatura, então as quatro linhas aparecem; a do PyTorch cresce com o número
de tokens, a do cudaintosh fica parada.

### RMSNorm, SwiGLU, RoPE, AdamW

`python -m cudaintosh.opbench layers`, float32, tamanhos do SmolLM2-135M, 30/12/2026, estado térmico **moderate** em
todas as linhas (não "nominal": considere os tempos absolutos um pouco lentos; as razões vêm de rodadas alternadas).

| op (forward + backward) | formato | PyTorch | cudaintosh | ganho |
|---|---|---:|---:|---:|
| RMSNorm | 1.024 x 576 | 0,654 ms | 0,170 ms | **3,84x** |
| RMSNorm | 4.096 x 576 | 3,008 ms | 0,814 ms | **3,69x** |
| SwiGLU | 1.024 x 1.536 | 1,013 ms | 0,597 ms | **1,70x** |
| SwiGLU | 4.096 x 1.536 | 3,954 ms | 2,278 ms | **1,74x** |
| RoPE (q: 9 cabeças, k: 3 cabeças, head dim 64) | 1.024 posições | 0,798 ms | 0,189 ms | **4,22x** |
| RoPE | 4.096 posições | 3,990 ms | 0,723 ms | **5,52x** |
| passo do AdamW, 134,5M de parâmetros, contra `torch.optim.AdamW()` (padrão) | | 105,0 ms | 44,9 ms | **2,34x** |
| passo do AdamW, contra `torch.optim.AdamW(fused=True)` | | 62,0 ms | 44,9 ms | **1,38x** |

Dados brutos de tudo acima: [`docs/data/`](docs/data/).

### Ponta a ponta (pendente)

Os números que importam são passos de treino completos (forward, backward e otimizador) em modelos de verdade, e o
contexto mais longo que ainda treina. Eles **ainda não foram medidos**: na madrugada de 30/12/2026 o Mac ficou horas
com pressão térmica "heavy" enquanto carregava, com passos até 12x mais lentos que numa execução fria, e esses
resultados foram descartados. Esta seção vai ser preenchida com o comando abaixo, que qualquer pessoa pode rodar:

```sh
python -m cudaintosh.campaign          # horas, a maior parte esperando o Mac esfriar; dá para retomar; grava docs/data/ e os gráficos
```

Ele mede SmolLM2-135M, GPT-2 small e Qwen2.5-0.5B com contexto de 512, 1.024 e 2.048 (o GPT-2 para nas suas 1.024
posições), float32 e bfloat16, batch 1 e 4: PyTorch (SDPA + `torch.optim.AdamW`) contra cudaintosh (`optimize()` +
`cudaintosh.AdamW`), rodando **em passo trocado**, um passo de treino de cada por vez, para o calor frear os dois
igual, com a mediana das razões entre passos vizinhos como número principal. Depois, o contexto mais longo que treina,
com e sem gradient checkpointing, uma conferência da loss em 40 passos com texto de verdade, e o GPT pequeno da v1.
Veja o [CONTRIBUTING.md](CONTRIBUTING.md#the-v2-campaign).

O que esperar, sem exagero: um passo de treino é quase todo multiplicação de matrizes, e isso o cudaintosh deixa com
o PyTorch. Os kernels aceleram o resto (atenção, a loss, as normas, o otimizador), então o ganho de ponta a ponta vai
ser menor que as razões por op acima, e maior em contexto longo e batch pequeno, onde atenção, loss e otimizador são
uma parte grande do passo. A economia de memória não encolhe desse jeito.

### v1: um GPT pequeno, passo de treino completo

Medido em 29/12/2026 com a v1 (os kernels de escala + máscara causal + softmax fundidos e de GELU), antes de os
kernels da v2 existirem: um GPT de caracteres com 10,8M de parâmetros (6 camadas, 6 cabeças, embedding 384, contexto
256, batch 32, float32, Tiny Shakespeare, AdamW), mediana de 40 passos medidos, cada backend no seu processo depois de
uma pausa para esfriar.

| backend | ms / passo | tokens / s | vs PyTorch `mps` |
|---|---:|---:|---:|
| **cudaintosh** v1 | **354,6** | **23.100** | **1,10x** |
| PyTorch `mps` + SDPA | 381,8 | 21.458 | 1,02x |
| PyTorch `mps` | 389,8 | 21.016 | 1,00x |
| MLX + `mx.compile` | 404,2 | 20.265 | 0,96x |
| MLX | 519,6 | 15.766 | 0,75x |

A mesma comparação pelo `optimize()` e pelo `cudaintosh.AdamW` da v2 faz parte da campanha acima
(`python -m cudaintosh.bench --lockstep --backends mps cudaintosh`). O MLX não foi comparado na v2.

## Ressalvas

- **Um chip, uma máquina.** Tudo acima é um MacBook Air M2. Outros chips podem dar diferente, para mais ou para menos;
  [mande seus números](#rode-no-seu-mac).
- **Limitação térmica sem ventoinha.** Um MacBook Air sob carga contínua, ou carregando, pode ficar muito tempo com
  pressão térmica "heavy", e aí o tempo de um passo varia várias vezes. As ferramentas registram o estado térmico de
  cada passo e a campanha intercala PyTorch e cudaintosh para os dois verem as mesmas condições; mesmo assim, feche
  os outros apps e desconfie de faixas largas.
- **Head dim 128** (muitos modelos de 1B para cima): os kernels de atenção não são mais rápidos que o SDPA aí, então
  o `optimize()` mantém o SDPA, a não ser que você peça os kernels para economizar memória.
- **Recursos não suportados caem no PyTorch** (lista [acima](#o-que-o-optimize-troca)); o relatório diz quais.
- **O transformers 5 reseta algumas camadas no `model.train()`.** A integração "kernels" dele apaga o `forward` de
  instância do RMSNorm a cada `train()` / `eval()`. O cudaintosh troca a classe do módulo, então a troca sobrevive;
  uma versão anterior da v2 perdia isso em silêncio.
- **O MLX não foi comparado na v2**, e o `torch.compile` (Inductor) no `mps` ainda não foi comparado.

## Como funciona

O backend `mps` do PyTorch roda a maioria das operações como kernels de GPU separados, e cada um lê as entradas da
memória e escreve a saída de volta. As multiplicações de matriz grandes são limitadas pela conta, e o PyTorch já faz
bem. Todo o resto é limitado pela memória: uma norma, uma ativação, um rotary embedding ou um passo do otimizador fazem
várias passadas inteiras sobre tensores grandes, e a atenção e a loss montam temporários de tamanho T x T e
tokens x vocabulário. O cudaintosh troca cada um desses grupos de passadas por um kernel Metal, e nunca monta os
temporários grandes:

- **A atenção** percorre as chaves em blocos com um softmax "online", usando as matrizes 8 x 8 de `simdgroup` que a
  GPU da Apple multiplica em hardware, e guarda só a saída e um número por linha de query; o backward recalcula os
  scores bloco a bloco (FlashAttention-2). [`kernels/flash_attention.py`](cudaintosh/kernels/flash_attention.py)
- **A loss** processa os tokens em pedaços: os logits de um pedaço, depois um kernel que calcula a loss e
  sobrescreve os logits com o gradiente, depois os gradientes do hidden e do peso, tudo durante o forward. Ela também
  quebra o produto de matrizes do tamanho do vocabulário em pedaços, porque os matmuls do `mps` ficam muito lentos
  com uma dimensão interna muito longa. [`kernels/cross_entropy.py`](cudaintosh/kernels/cross_entropy.py)
- **RMSNorm, SwiGLU, RoPE e AdamW** viram uma passada no forward e uma ou duas no backward
  ([`kernels/`](cudaintosh/kernels/)).

Os kernels são código Metal em strings, compilados na hora com `torch.mps.compile_shader`, que já vem com o PyTorch;
por isso instalar o cudaintosh é só `pip install`. Modelos do Hugging Face são trocados pela própria interface de
atenção do transformers e por trocas por módulo; os outros, por um backend pequeno do TorchDynamo que procura os
padrões no grafo. Cada arquivo de kernel explica nos comentários como as threads dividem o trabalho.

## Rode no seu Mac

```sh
pip install -e ".[hf,mlx]"                     # num clone deste repositório
python -m cudaintosh.campaign                  # v2: tudo, dá para retomar; --quick para um teste rápido
python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa cpu --cooldown 60   # bench da v1
```

Depois abra uma [issue de resultado de benchmark](https://github.com/matheussantosr/cudaintosh/issues/new?template=benchmark_result.yml)
com a saída. Resultados de chips M1, M3 e M4, e de Macs com ventoinha, são muito bem-vindos.

Outras ferramentas do repositório:

```sh
python -m cudaintosh.opbench attention        # um kernel contra a op do PyTorch que ele substitui (também loss, layers)
python -m cudaintosh.memory search --model HuggingFaceTB/SmolLM2-135M   # contexto mais longo que treina
python -m cudaintosh.memory speed --model HuggingFaceTB/SmolLM2-135M    # passos completos, PyTorch e cudaintosh em passo trocado
python -m cudaintosh.profile --hf HuggingFaceTB/SmolLM2-135M --backend cudaintosh-adamw   # para onde vai o tempo de um passo
python -m cudaintosh.dashboard                # PyTorch contra cudaintosh, ao vivo no navegador (GPT pequeno)
python -m cudaintosh.plots                    # redesenha os gráficos de docs/images a partir de docs/data
python -m pytest tests                        # cada kernel contra o PyTorch, forward e backward
```

## Roadmap

- [x] Benchmark com sincronização, aquecimento e registro térmico; softmax fundido e GELU da v1
- [x] Atenção em blocos (flash), forward e backward, com máscaras de padding e grouped-query attention
- [x] Linear + cross-entropy fundidos, RMSNorm, SwiGLU, RoPE, AdamW
- [x] `cudaintosh.optimize` para modelos do Hugging Face (Llama, Qwen2, Qwen3, Mistral, GPT-2)
- [ ] Números de ponta a ponta da v2 num Mac frio (`python -m cudaintosh.campaign`)
- [ ] Atenção mais rápida com head dim 128
- [ ] Comparar com o `torch.compile` (Inductor) no `mps`, e com o MLX em bf16
- [ ] Resultados em mais chips: M1, M3, M4, Pro, Max, Ultra (aí entra você)

## Contribuindo

Relatos de bug, números de benchmark, modelos que o `optimize` deveria entender e kernels novos são todos bem-vindos.
Veja o [CONTRIBUTING.md](CONTRIBUTING.md) (em inglês) para instalação, testes, a campanha de medição e um passo a
passo para adicionar um kernel.

## Licença

[MIT](LICENSE). Só Mac, de propósito: não há planos para Windows ou Linux (eles têm CUDA).
