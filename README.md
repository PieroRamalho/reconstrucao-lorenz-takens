# Reconstruindo o atrator de Lorenz a partir de uma única variável (Teorema de Takens)

Animação que mostra como a **imersão de atrasos** (*delay embedding*) reconstrói a dinâmica do sistema de Lorenz usando apenas a série temporal x(t).

![Original x Reconstrução](reconstrucao.png)

## A ideia

O sistema de Lorenz tem três variáveis (x, y, z). Medindo só x(t), montamos pontos com cópias atrasadas do próprio sinal:

    [ x(t), x(t − τ), x(t − 2τ) ]

Pelo Teorema de Takens (1981), o objeto obtido é equivalente ao atrator original: preserva a topologia e a dinâmica. Esse resultado é a base do *Empirical Dynamic Modeling* (EDM), usado para previsão de séries temporais não lineares.

## Detalhes da simulação

- Lorenz com σ = 10, ρ = 28, β = 8/3, integrado com `scipy.integrate.solve_ivp` (DOP853), passo 0,01
- Transiente inicial descartado
- Imersão em 3 dimensões com τ = 0,1 (10 passos)

A escolha de τ importa: com τ muito grande (por exemplo 0,6) as coordenadas atrasadas perdem relação entre si e a reconstrução fica emaranhada.

![Comparação τ = 0,1 vs τ = 0,6](comparacao.png)

## Como rodar

```bash
pip install -r requirements.txt
python takens_video.py preview   # salva quadros de prévia
python takens_video.py render    # renderiza as cenas em MP4 (requer ffmpeg)
```

O atraso pode ser alterado pela variável de ambiente `TAU_STEPS` (padrão 10, ou seja, τ = 0,1):

```bash
TAU_STEPS=6 python takens_video.py render
```

## Autor

Piero Ruzzi Ramalho, mestre em Matemática Aplicada (IMECC–UNICAMP).
[LinkedIn](https://www.linkedin.com/in/piero-ruzzi-ramalho-7008623a0)
