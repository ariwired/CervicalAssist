# Relatório de Validação dos Splits

Este relatório verifica (1) ausência de Prior Probability Shift entre os conjuntos de treino, validação e teste, e (2) ausência de Data Leakage entre eles.

## 1. Teste Qui-Quadrado de Homogeneidade

H0: a distribuição de classes do split é igual à da população total. Limiar: p_valor >= 0.05.

| split   |   estatistica_chi2 |   graus_liberdade |   p_valor | status   |
|:--------|-------------------:|------------------:|----------:|:---------|
| train   |            25.6965 |                 2 |    0      | FALHOU   |
| val     |             2.5059 |                 2 |    0.2857 | PASSOU   |
| test    |            23.3418 |                 2 |    0      | FALHOU   |


## 2. Divergência de Jensen-Shannon (JSD)

Limiar de referência: JSD < 0.02.

| comparacao               |    jsd | status   |
|:-------------------------|-------:|:---------|
| train_vs_populacao_total | 0.0238 | FALHOU   |
| val_vs_populacao_total   | 0.0228 | FALHOU   |
| test_vs_populacao_total  | 0.052  | FALHOU   |
| train_vs_val             | 0.0445 | FALHOU   |
| train_vs_test            | 0.0754 | FALHOU   |
| val_vs_test              | 0.0394 | FALHOU   |


## 3. Entropia de Shannon (desbalanceamento)

Razão H/H_max próxima de 1 indica distribuição balanceada; valores baixos indicam desbalanceamento e motivam o uso de pesos na função de perda.

| split   |   n_classes |   entropia |   entropia_maxima |   razao_h_hmax |
|:--------|------------:|-----------:|------------------:|---------------:|
| train   |           3 |     1.3045 |             1.585 |         0.823  |
| val     |           3 |     1.3726 |             1.585 |         0.866  |
| test    |           3 |     1.4247 |             1.585 |         0.8989 |


## 4. Data Leakage — Interseção de caminhos de imagens

A interseção dos caminhos (filepath) entre splits deve ser vazia.

| comparacao         |   n_intersecao | status   | observacao   |
|:-------------------|---------------:|:---------|:-------------|
| train ∩ val        |              0 | PASSOU   |              |
| train ∩ test       |              0 | PASSOU   |              |
| val ∩ test         |              0 | PASSOU   |              |
| train ∩ val ∩ test |              0 | PASSOU   |              |


## 5. Data Leakage — Interseção de patient_id

A interseção de identificadores de paciente/célula entre splits deve ser vazia. NOTA: para o SIPaKMeD, patient_id é o cell_id real (crops da mesma célula agrupados). Para o Herlev, patient_id é o identificador da imagem-fonte (podemos chamar de lâmina), extraído do padrão de nome de arquivo, agrupando múltiplos recortes da mesma imagem de microscópio. O split de teste do Herlev preserva a divisão oficial dos autores, o que pode gerar overlaps residuais pontuais na fronteira desse split.

| comparacao         | tipo   |   n_intersecao | status   | observacao                       |
|:-------------------|:-------|---------------:|:---------|:---------------------------------|
| train ∩ val        | cells  |              0 | PASSOU   |                                  |
| train ∩ test       | cells  |              1 | FALHOU   | 1 valores duplicados encontrados |
| val ∩ test         | cells  |              0 | PASSOU   |                                  |
| train ∩ val ∩ test | cells  |              0 | PASSOU   |                                  |


## 6. Viés de Domínio (Domain Shift)

Verifica se alguma classe Bethesda é composta quase inteiramente (>90%) por imagens de um único dataset de origem. Se falhar, o modelo corre o risco de aprender a "assinatura" do microscópio" em vez das características biológicas reais da célula.

| classe   | dataset_dominante_pct   | distribuicao                   | status   |
|:---------|:------------------------|:-------------------------------|:---------|
| HSIL     | 100.0%                  | herlev: 100.0%                 | FALHOU   |
| LSIL     | 90.0%                   | herlev: 10.0%, sipakmed: 90.0% | PASSOU   |
| NILM     | 90.9%                   | herlev: 9.1%, sipakmed: 90.9%  | FALHOU   |
