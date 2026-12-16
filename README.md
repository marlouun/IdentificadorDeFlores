# Identificador Inteligente de Flores 🌸

> Rede neural (MLP, Scikit-learn) que classifica a espécie de uma flor Iris a partir de quatro medidas, com interface web em **Streamlit**.
>
> **Stack:** Python · Scikit-learn · NumPy · Joblib · Streamlit

![Aplicação identificando uma flor Setosa e mostrando as probabilidades](docs/flores-app.png)

Projeto da disciplina de Inteligência Artificial. A ideia é treinar uma **rede neural artificial** para identificar três espécies de flores a partir de quatro medidas e depois usar essa rede em uma aplicação simples no navegador.

Este README foi feito para quem está começando do zero. Não precisa conhecer redes neurais para conseguir rodar o projeto.

## 1. O que o projeto faz?

O usuário informa quatro medidas de uma flor (em centímetros):

- comprimento da sépala;
- largura da sépala;
- comprimento da pétala;
- largura da pétala.

A rede neural analisa essas medidas e prevê uma das três espécies:

- **Setosa**
- **Versicolor**
- **Virginica**

A aplicação mostra a espécie prevista e as probabilidades estimadas para cada espécie. Ela **não analisa fotos**: funciona com as medidas digitadas pelo usuário.

## 2. Entendendo a ideia sem complicação

Uma rede neural é um modelo matemático que aprende padrões a partir de exemplos. Aqui, usamos a base de dados **Iris**, que já vem na biblioteca Scikit-learn.

A base tem **150 flores**, sendo **50 de cada espécie**. Cada flor possui as quatro medidas e sua espécie correta.

O processo é o seguinte:

1. Mostramos vários exemplos à rede neural.
2. A rede tenta aprender a relação entre medidas e espécies.
3. Durante o treinamento, ela ajusta os valores internos chamados **pesos** para reduzir os erros.
4. Depois, fazemos testes com flores que não foram usadas no treinamento.
5. Salvamos o modelo aprendido para a aplicação usar sem treinar tudo de novo.

### Palavras que aparecem no código

| Termo | Significado |
| --- | --- |
| Dataset | Conjunto de exemplos usado no projeto (Iris) |
| Características (X) | As quatro medidas de cada flor |
| Classe (y) | A espécie correta: 0 = Setosa, 1 = Versicolor, 2 = Virginica |
| Treinamento | Etapa em que a rede aprende ajustando seus pesos |
| Camada oculta | Parte da rede que combina informações para encontrar padrões |
| Teste | Avaliação com exemplos que ficaram fora do treinamento |
| Acurácia | Percentual de previsões corretas no teste |
| Modelo .pkl | Arquivo com a rede já treinada |

## 3. Como nossa rede foi configurada

Usamos o **MLPClassifier** da biblioteca Scikit-learn. MLP significa *Multilayer Perceptron*, um tipo de rede neural artificial.

- **Entrada:** 4 características da flor.
- **Camada oculta:** 1 camada com 8 neurônios (`hidden_layer_sizes=(8,)`).
- **Saída:** 3 classes possíveis.
- **Função de ativação:** ReLU.
- **Otimizador:** Adam (método para ajustar os pesos).
- **Limite de iterações:** 2000.
- **Normalização:** StandardScaler, para colocar as medidas em escalas apropriadas antes do treinamento.

Dividimos os dados em **120 flores para treinamento (80%)** e **30 para teste (20%)**. Usamos `stratify=y` para manter a proporção das espécies nos dois conjuntos e `random_state=42` para reproduzir a divisão e a inicialização.

### Resultado que obtivemos até agora

No teste realizado pelo grupo, a rede acertou **28 de 30 flores: 93,33% de acurácia**.

| Espécie | Acertos | Total testado |
| --- | ---: | ---: |
| Setosa | 10 | 10 |
| Versicolor | 9 | 10 |
| Virginica | 9 | 10 |

Uma Versicolor foi confundida com Virginica e uma Virginica com Versicolor. Isso mostra que a rede aprendeu bem com esses exemplos, mas não é perfeita. Esse percentual representa **esse teste específico**, não uma garantia para qualquer flor.

## 4. Arquivos do repositório

```text
IdentificadorDeFlores/
├── app.py
├── treinamento.py
└── modelo/
    └── rede_neural_iris.pkl
```

**`treinamento.py`**: carrega o Iris Dataset, separa os dados, cria a rede neural, treina, testa, exibe o relatório e salva o modelo.

**`modelo/rede_neural_iris.pkl`**: rede neural treinada. A aplicação lê esse arquivo para fazer previsões.

**`app.py`**: interface criada com Streamlit. Recebe as quatro medidas, chama o modelo treinado e mostra a classificação.

**Importante:** para simplesmente usar a aplicação, **não é necessário treinar novamente**. O modelo `.pkl` já está no repositório.

## 5. Como baixar e executar no computador

### Passo 1 — Instalar as ferramentas

É necessário ter:

- [Python](https://www.python.org/downloads/) (usamos Python 3.12);
- [VS Code](https://code.visualstudio.com/) ou outro editor;
- Git, se quiser clonar o repositório pelo terminal.

### Passo 2 — Baixar o projeto

No terminal, execute:

```bash
git clone https://github.com/marlouun/IdentificadorDeFlores.git
cd IdentificadorDeFlores
```

Também é possível clicar em **Code > Download ZIP** no GitHub, extrair os arquivos e abrir a pasta no VS Code.

### Passo 3 — Instalar as bibliotecas

Dentro da pasta do projeto, execute:

```bash
python -m pip install streamlit scikit-learn numpy joblib
```

São as bibliotecas usadas pelos arquivos atuais:

- **Scikit-learn:** cria, treina e avalia a rede.
- **Streamlit:** cria a página web.
- **NumPy:** organiza as quatro medidas enviadas à rede.
- **Joblib:** salva e carrega o modelo treinado.

### Passo 4 — Abrir a aplicação

No terminal, dentro da pasta do projeto:

```bash
python -m streamlit run app.py
```

O Streamlit normalmente abre a página em:

**http://localhost:8501**

Se for a primeira vez que está usando o Streamlit, ele pode pedir um e-mail. É opcional: basta apertar Enter sem preencher.

Não feche o terminal enquanto estiver usando o sistema. Para encerrar, pressione **Ctrl + C** no terminal.

### Passo 5 — Fazer um teste

Digite as quatro medidas na ordem mostrada na interface:

| Medida | Teste Setosa | Teste Versicolor | Teste Virginica |
| --- | ---: | ---: | ---: |
| Comprimento da sépala | 5.1 | 7.0 | 6.3 |
| Largura da sépala | 3.5 | 3.2 | 3.3 |
| Comprimento da pétala | 1.4 | 4.7 | 6.0 |
| Largura da pétala | 0.2 | 1.4 | 2.5 |

Clique em **Identificar espécie**. Esses são exemplos conhecidos do Iris Dataset. Confiram o resultado devolvido pela rede.

> As probabilidades exibidas são estimativas do modelo, não garantias de acerto. Como estamos usando apenas quatro medidas, o sistema tem finalidade demonstrativa/educacional.

## 6. Como treinar a rede novamente

Se quiser mexer nas configurações da rede e observar o efeito, execute:

```bash
python treinamento.py
```

O script vai treinar, mostrar a acurácia, o relatório de classificação e a matriz de confusão, e **sobrescrever** o arquivo `modelo/rede_neural_iris.pkl` com o novo modelo.

Para começar a experimentar, dá para alterar o número de neurônios em `hidden_layer_sizes=(8,)`, por exemplo. Depois compare os resultados dos testes para ver se melhorou ou piorou.

Se a aplicação já estiver aberta, atualize/reinicie o Streamlit depois de treinar para usar o novo arquivo.

## 7. Onde cada um pode mexer?

| Arquivo | O que dá para fazer |
| --- | --- |
| `treinamento.py` | Estudar e experimentar a arquitetura, treinamento e métricas |
| `app.py` | Melhorar textos, layout, campos e apresentação dos resultados |
| `modelo/rede_neural_iris.pkl` | É gerado pelo treinamento: não editar manualmente |
| `README.md` | Atualizar explicações e instruções conforme o projeto evoluir |

### Para colaborar pelo GitHub

Depois de clonar o projeto, antes de começar, atualize sua cópia:

```bash
git pull
```

Crie uma branch para sua alteração (exemplo):

```bash
git switch -c melhoria-interface
```

Depois de editar e testar:

```bash
git add .
git commit -m "Melhora a interface da aplicacao"
git push -u origin melhoria-interface
```

No GitHub, abra um **Pull Request** para o grupo revisar e juntar a alteração à branch `main`. Para enviar alterações, é preciso ter permissão no repositório ou usar um fork.

É melhor não sair alterando a `main` ao mesmo tempo que outra pessoa. Se o treinamento for modificado, avise o grupo porque isso pode mudar o modelo `.pkl` e os resultados.

## 8. Erros comuns

**`python` não é reconhecido:** confira se o Python está instalado e selecionado no VS Code. No Windows, tente `py` no lugar de `python`.

**`No module named streamlit` ou `sklearn`:** instale as bibliotecas do Passo 3, usando o mesmo Python que está executando o projeto.

**`FileNotFoundError: modelo/rede_neural_iris.pkl`:** execute o comando com o terminal aberto **na pasta raiz do projeto**. Se o arquivo não estiver lá, rode `python treinamento.py` para gerá-lo.

**A página não abriu sozinha:** copie o endereço local exibido no terminal, normalmente `http://localhost:8501`, e abra no navegador.

**Erro ao carregar o `.pkl`:** pode haver incompatibilidade de versões de bibliotecas. Instale as dependências novamente ou gere o modelo executando `python treinamento.py` no seu ambiente. Carregue arquivos `.pkl` apenas de fontes confiáveis.

## 9. O que falta para o trabalho?

A parte principal da rede e a interface já estão implementadas no repositório. Ainda precisamos testar a aplicação com o grupo e preparar a entrega:

- [x] Escolher o problema e as três classes.
- [x] Carregar a base Iris.
- [x] Configurar e treinar a rede.
- [x] Avaliar os resultados.
- [x] Criar a interface inicial.
- [ ] Validar a aplicação nos computadores do grupo.
- [ ] Preparar slides e explicações de cada etapa.
- [ ] Organizar os arquivos para entregar no Moodle.

**Resumo para a apresentação:** treinamos uma rede neural com 120 exemplos de flores e testamos com 30. Ela acertou 28 classificações (93,33%). Depois, colocamos o modelo treinado em uma aplicação web que permite identificar uma espécie a partir de quatro medidas.

---

Projeto acadêmico de Inteligência Artificial desenvolvido para aprender, na prática, como funciona o treinamento e a aplicação de redes neurais artificiais.
