<p align="right"><a href="README.md">English</a> · <b>Português (Brasil)</b> · <a href="README.de.md">Deutsch</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/lockup-dark.svg">
    <img src="docs/logo/lockup.svg" alt="cudaintosh" width="460">
  </picture>
</p>

**A CUDA nunca chegou ao Macintosh. Então a gente escreveu uns kernels por conta própria.**

O cudaintosh deixa o treino de modelos PyTorch mais rápido em Macs com Apple Silicon, com kernels Metal escritos à mão
e uma linha de código. Sem compilar C++, sem Xcode, sem sair do PyTorch.

[![tests](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml/badge.svg)](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench-dark.svg">
  <img alt="Milissegundos por passo de treino em cada backend num MacBook Air M2. O cudaintosh é o mais rápido." src="docs/images/bench-light.svg">
</picture>

```python
import cudaintosh

model = cudaintosh.optimize(model.to("mps"))  # pronto; treine como sempre
```

> **Status: no começo, e sem exagero.** Hoje um kernel deixa um passo de treino de verdade mais rápido: 1,10x num GPT
> de 10,8M de parâmetros num MacBook Air M2 (medição e ressalvas [abaixo](#resultados)). É um começo, não uma
> revolução. A ideia é ir somando kernels fundidos até treinar num Mac deixar de parecer gambiarra, medindo cada
> afirmação.

## Instalação

Você precisa de um Mac com Apple Silicon (M1 ou mais novo), Python 3.10+ e PyTorch 2.6+ (desenvolvido no macOS 26 com
PyTorch 2.16).

```sh
pip install git+https://github.com/matheussantosr/cudaintosh
```

A partir do código, com MLX para os benchmarks de comparação e pytest para os testes:

```sh
git clone https://github.com/matheussantosr/cudaintosh && cd cudaintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mlx,dev]"
```

## Começo rápido

```python
import torch
import cudaintosh

model = MyGPT().to("mps")
model = cudaintosh.optimize(model)          # o mesmo objeto, alterado no lugar

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for x, y in batches:
    loss = model(x, y)                     # na 1ª chamada o cudaintosh analisa o modelo e mostra o que trocou
    opt.zero_grad()
    loss.backward()
    opt.step()
```

No primeiro forward ele mostra algo assim:

```
cudaintosh: active
  replaced 6 x scale + causal mask + softmax -> fused Metal kernel
  replaced 6 x GELU -> Metal GELU
```

Se não achar nada que consiga acelerar, ele se remove, deixa o seu modelo exatamente como estava e avisa.
`cudaintosh.report(model)` diz a qualquer momento o que foi encontrado, inclusive o que ficou de fora e por quê.

### O que o `optimize` consegue encontrar

| padrão no seu modelo | trocado por | efeito medido aqui |
|---|---|---|
| `att = (q @ k.transpose(-2, -1)) * scale`<br>`att = att.masked_fill(mask, float("-inf"))`<br>`att = F.softmax(att, dim=-1)`<br>(nanoGPT, "Let's build GPT" e a maioria dos GPTs pequenos) | um único kernel Metal que faz escala + máscara causal + softmax, no forward e no backward | de 3,2x a 4,1x na operação, 1,10x no passo de treino |
| `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, sem máscara e sem dropout | o mesmo kernel fundido entre duas multiplicações de matriz | cerca de 1,4x mais rápido que o SDPA do PyTorch no mps, forward + backward, em todos os contextos de 128 a 2048, mas usa mais memória que o SDPA (veja os [resultados](#resultados)) |
| `nn.GELU()` e `F.gelu(x)` (forma exata) | GELU em Metal | mesma velocidade do PyTorch (que já está no limite da banda de memória) |

O resto roda como PyTorch normal. Em especial, o cudaintosh **não** mexe (ainda) em: máscaras de atenção que vêm das
entradas (máscaras de padding), `masked_fill` com `torch.finfo(dtype).min` em vez de `-inf`, SDPA com `attn_mask` ou
dropout, LayerNorm, multiplicações de matriz, otimizadores, ou qualquer coisa fora do device `mps`. Cada troca confere
as entradas de novo na hora de rodar (device, dtype, formatos e se a máscara é mesmo causal) e volta para o código
original do PyTorch se algo não bater. Um falso positivo custa velocidade, não resultado errado.

Como funciona: o `optimize` embrulha o `forward` do seu modelo num `torch.compile` com um backend próprio e pequeno
(não o Inductor). O TorchDynamo captura o forward como um grafo; o cudaintosh procura os padrões nele, troca pelas suas
operações e roda o grafo como PyTorch eager comum. Parâmetros, buffers e `state_dict` ficam intactos. Dois detalhes: o
rastreamento deixa o primeiro passo mais lento (menos de um segundo no modelo do benchmark), e um `copy.deepcopy` de um
modelo otimizado compartilha o forward embrulhado, então otimize a cópia separadamente.

### As operações

Se o `optimize` não conseguir acompanhar o seu modelo, chame os kernels direto. Eles rodam o kernel Metal em tensores
`mps` (float32, float16, bfloat16) e caem no PyTorch comum em qualquer outro caso, com autograd nos dois:

```python
import cudaintosh.ops as cops

y = cops.causal_attention(q, k, v)                     # (batch, heads, T, head_dim), como SDPA com is_causal=True
p = cops.causal_softmax(scores, scale=head_dim ** -0.5)  # softmax(scores * scale) com máscara causal
h = cops.gelu(x)
```

## Dashboard ao vivo

```sh
python -m cudaintosh.dashboard                        # PyTorch (mps) vs cudaintosh, ao vivo no navegador
python -m cudaintosh.dashboard --lanes mps cudaintosh mlx --steps 500
```

Ele treina o mesmo modelo com os mesmos batches em cada pista, um passo de cada vez, alternando, e desenha tempo por
passo, tokens por segundo, loss e memória enquanto acontece. Só biblioteca padrão e um arquivo HTML.

## Resultados

Todos os números abaixo foram medidos numa máquina só: **MacBook Air M2 (GPU de 8 núcleos, 16 GB, sem ventoinha),
macOS 26.3, Python 3.12.13, PyTorch 2.16.0, MLX 0.33.0, float32, em 29/12/2026.**

O modelo é um GPT de caracteres no espírito do "Let's build GPT" do Karpathy: 6 camadas, 6 cabeças, embedding 384,
contexto 256, batch 32, GELU, sem dropout, 10,8M de parâmetros, treinado no Tiny Shakespeare com AdamW (lr 3e-4). O
mesmo modelo está escrito em PyTorch e em MLX, com a mesma inicialização, as mesmas configurações do otimizador e os
mesmos batches. Todo passo termina com uma sincronização completa da GPU; os 10 primeiros de 50 passos não entram na
conta (na CPU, 20 passos); o número é a mediana. Cada backend roda no seu próprio processo, depois de uma pausa para o
Mac esfriar, e o estado térmico do macOS é registrado a cada passo.

| backend | ms / passo (mediana) | p10 a p90 | tokens / s | vs PyTorch mps |
|---|---:|---:|---:|---:|
| **cudaintosh** (PyTorch `mps` + kernels Metal) | **354,6** | 354,3 a 354,9 | **23.100** | **1,10x** |
| PyTorch `mps`, `scaled_dot_product_attention` | 381,8 | 377,5 a 398,2 | 21.458 | 1,02x |
| PyTorch `mps` | 389,8 | 389,7 a 390,1 | 21.016 | 1,00x |
| MLX, `mx.compile` | 404,2 | 403,6 a 405,8 | 20.265 | 0,96x |
| MLX | 519,6 | 518,9 a 520,7 | 15.766 | 0,75x |
| MLX, `mx.fast.scaled_dot_product_attention` | 677,1 | 570,9 a 928,4 | 12.099 | 0,58x |
| PyTorch CPU | 1.664,6 | 1.507,7 a 1.753,0 | 4.921 | 0,23x |

Comando: `python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa mlx-sdpa cpu --cooldown 60`
(dados brutos em [`docs/data/bench.json`](docs/data/bench.json)). Nessa rodada o backend cudaintosh ligava os kernels
por flags no modelo do benchmark; agora ele passa pelo `cudaintosh.optimize`, que usa os mesmos kernels. Uma rodada mais
curta pelo `optimize`, na mesma noite, deu 379,3 ms contra 417,5 ms do PyTorch puro, de novo 1,10x (20 passos, estado
térmico "fair", por isso os dois ficaram mais lentos que na tabela).

Ressalvas, sem rodeio:

- **Um modelo, um chip.** Um modelo maior passa mais tempo em multiplicações de matriz, que o cudaintosh não toca, então
  provavelmente ganha menos que 1,10x (ainda não medido). Outros chips podem variar para os dois lados.
  [Mande os seus números.](#rode-o-benchmark-no-seu-mac-e-mande-os-números)
- **O MLX foi mais lento que o PyTorch aqui**, o contrário do que muita gente espera. Eu ainda não fiz o profile do
  lado do MLX, então leia essas linhas como "o que este benchmark mediu", não como veredito sobre o MLX.
- **Algumas linhas têm ruído.** PyTorch e cudaintosh rodaram com estado térmico "nominal" e faixa p10 a p90 abaixo de
  1%; das linhas do MLX em diante o Mac marcava "fair". As duas linhas de SDPA e a da CPU tiveram faixas largas; uma
  rodada anterior deu 377,5 ms para o SDPA do PyTorch, 483,4 ms para o SDPA rápido do MLX e 1.162,1 ms para a CPU.
  Mais tarde, na mesma noite, com outros apps ocupados, os passos de todos os backends ficaram até 10x mais lentos no
  meio da rodada, e essas rodadas foram descartadas. Num Mac sem ventoinha, rode o bench mais de uma vez e desconfie de
  faixa larga.
- **Mesma loss.** Em 50 passos, as curvas de loss do cudaintosh e do PyTorch diferem no máximo 8e-6. A memória é a
  mesma do PyTorch puro (1.635 vs 1.636 MB); o SDPA do PyTorch usou menos (1.421 MB).

### O softmax fundido em vários tamanhos de contexto

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/softmax-sweep-dark.svg">
  <img alt="Ganho do kernel fundido de escala, máscara causal e softmax sobre o PyTorch em contextos de 128 a 2048: entre 3,2x e 4,1x." src="docs/images/softmax-sweep-light.svg">
</picture>

`python -m cudaintosh.opbench sweep`, forward + backward, float32, 8192 tokens por batch, 6 cabeças; PyTorch e
cudaintosh foram cronometrados em rodadas alternadas, para que uma máquina ocupada ou quente atrase os dois por igual.
Essa rodada pegou estado térmico "fair" e carga de fundo, então os tempos absolutos ficaram acima dos de um Mac parado
(num Mac parado, com T = 256: 8,21 ms no PyTorch contra 2,25 ms, 3,6x); o gráfico mostra as razões. Na mesma rodada,
a atenção causal inteira (cabeças de tamanho 64) pelo `cudaintosh.ops.causal_attention` contra o
`scaled_dot_product_attention` do PyTorch: 5,4 vs 7,7 ms com T = 128, 9,2 vs 13,1 com 256, 16,5 vs 23,7 com 512,
39,9 vs 55,5 com 1024 e 249 vs 363 com 2048 (dados brutos em [`docs/data/softmax-sweep.json`](docs/data/softmax-sweep.json)).

O kernel de GELU tem a mesma velocidade do PyTorch (uns 90 GB/s, perto da banda de memória do M2; 1,00x no forward e
no backward). Uma operação elementwise sozinha não tem como ganhar de um bom kernel; ela vai ajudar quando estiver
fundida com a multiplicação de matriz que vem antes. Está no repositório como o exemplo completo mais simples de um
kernel.

## Como funciona

O backend `mps` do PyTorch roda a maioria das operações como kernels de GPU separados, e cada um lê as entradas da
memória e escreve a saída de volta. Para multiplicações de matriz grandes, tudo bem: elas são limitadas por conta, e
neste M2 já rodam a uns 80% do pico estimado da GPU em float32. Mas um terço do passo de um GPT pequeno é o oposto:
operações elementwise baratas, cada uma dando uma passada inteira por tensores grandes. A atenção é o pior caso:
escalar, mascarar e aplicar softmax na matriz de scores (batch, cabeças, T, T) custa três passadas no forward e três no
backward, de 50 MB cada no modelo do benchmark.

O cudaintosh troca grupos dessas passadas por um único kernel Metal. O softmax fundido entrega cada linha da matriz de
scores a um SIMD group (32 threads da GPU), lê só a metade visível do triângulo causal, calcula o máximo e a soma numa
passada só com o truque do "online softmax" e escreve as probabilidades uma vez; o backward também é uma passada só. Os
kernels são código Metal em strings, compilados em tempo de execução com `torch.mps.compile_shader`, que já vem no
PyTorch, então instalar o cudaintosh é só `pip install`. Leia
[`cudaintosh/kernels/softmax.py`](cudaintosh/kernels/softmax.py): o arranjo das threads e o online softmax estão
explicados nos comentários.

## Próximos passos

- [x] Benchmark: PyTorch `mps` vs MLX vs CPU, com sincronização, aquecimento e acompanhamento térmico
- [x] Primeiros kernels: GELU, escala + máscara causal + softmax fundidos (forward e backward)
- [x] `cudaintosh.optimize(model)`
- [ ] Atenção fundida que nunca escreve a matriz T x T (no estilo flash attention): menos memória e o próximo grande ganho
- [ ] Treino em float16 / bfloat16 com `torch.autocast`, comparado com o MLX em bf16
- [ ] LayerNorm fundida, e GELU fundido na multiplicação de matriz que vem antes
- [ ] Profile do lado do MLX para entender por que ele foi mais lento aqui
- [ ] Comparar com o `torch.compile` (Inductor) no `mps`
- [ ] Resultados em mais chips: M1, M3, M4, Pro, Max, Ultra (é aqui que você entra)

## Rode o benchmark no seu Mac e mande os números

Os números acima vêm de um chip só. Se você tem outro Mac, dois comandos dão os seus:

```sh
pip install -e ".[mlx]"     # num clone deste repositório
python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa cpu --cooldown 60
```

Depois abra uma [issue de resultado de benchmark](https://github.com/matheussantosr/cudaintosh/issues/new?template=benchmark_result.yml)
e cole a saída. Leva de 15 a 20 minutos, a maior parte esperando o Mac esfriar entre um backend e outro. Resultados de
chips M1, M3 e M4, e de Macs com ventoinha, são especialmente bem-vindos.

Outras ferramentas no repositório:

```sh
python -m cudaintosh.profile          # para onde vai o tempo de GPU de um passo de treino no mps, por operação
python -m cudaintosh.opbench softmax  # um kernel contra as operações do PyTorch que ele substitui
python -m cudaintosh.opbench sweep    # o softmax fundido com contextos de 128 a 2048
python -m cudaintosh.plots            # refaz os gráficos de docs/images a partir de docs/data
python -m pytest tests               # cada kernel contra o PyTorch, forward e backward
```

## Contribuindo

Relatos de bug, números de benchmark, modelos que o `optimize` deveria entender e kernels novos são todos bem-vindos.
Veja o [CONTRIBUTING.md](CONTRIBUTING.md) (em inglês) para configurar o ambiente, rodar os testes e um passo a passo de
como adicionar um kernel.

## Licença

[MIT](LICENSE). Só Mac, de propósito: não há planos para Windows ou Linux (eles já têm CUDA).
