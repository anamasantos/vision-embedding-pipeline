# DINOv2 Vision Embedding Pipeline 🦖

Um pipeline de visão computacional robusto e incremental para extração de *embeddings* utilizando o modelo **DINOv2** da Meta, com infraestrutura de cache e persistência baseada em **MinIO (S3)** e **MongoDB**, além de integração direta com o **FiftyOne Brain** para controle de qualidade de dados (Data Leak Prevention) e treinamento de um classificador SVM.

## 🌟 Arquitetura e Fluxo de Trabalho (Cascata Macro/Micro)

O sistema utiliza uma arquitetura de **Inferência em Cascata** para otimizar o processamento de imagens de alta resolução, focando o poder computacional da GPU apenas em regiões de interesse (ROIs).

```mermaid
graph TD
    A[Dataset Inicial] -->|DVC Change Detect| B(start_pipe.py)
    B --> C{CropEngine}
    C -->|10x Fundo_Macro| D[MinIO S3]
    C -->|10x Fundo_Micro| D
    C -->|Crops de Classe| D
    D --> E[FiftyOne Manager]
    E -->|Uniqueness & Split| F[MongoDB]
    F --> G{EmbeddingEngine}
    G -->|Train SVM Macro| H[svm_macro.pkl]
    G -->|Train SVM Micro| I[svm_micro.pkl]
    H --> J{InferenceEngine}
    I --> J
    J -->|Passo 1: Macro Scan| K[Heatmap de Pessoas]
    K -->|Heatmap Verification / Blobs| L[Single Person ROI]
    L -->|Passo 2: Micro Scan Global| M[Heatmap de EPIs]
    M -->|Blob Extraction| N[Deteções Finais unificadas]
```

### 🧠 Lógica de Processamento
1.  **Extração de Fundo Dual:** Gera amostras de `Fundo_Macro` (retangular) e `Fundo_Micro` (quadrado) para treinar o modelo a rejeitar o cenário e ruídos de textura.
2.  **Cascata Inteligente:**
    -   **Macro (Pessoa):** Varre a imagem com janelas largas (ex: 224x448) para localizar seres humanos. Usa um **Heatmap** para unificar múltiplas janelas em uma única região sólida (Blob).
    -   **Micro (EPIs):** Realiza uma varredura ultra-fina apenas dentro das bboxes de pessoas detectadas. A inferência é **paralelizada globalmente** (todos os patches de todas as pessoas em um único batch de GPU).
3.  **Verificação por Blobs:** As bboxes finais de EPIs não são baseadas apenas em uma janela isolada, mas na densidade do mapa de calor, garantindo que apenas regiões consolidadas sejam marcadas.

## 🏗️ Diagrama de Classes

```mermaid
classDiagram
    class MinioManager {
        +s3_client
        +upload_folder_parallel()
        +sync_bucket_to_local()
        +preparar_storage()
    }
    class CropEngine {
        +classes: list
        +processar_dataset()
        -_gerar_crops_fundo()
    }
    class FiftyOneManager {
        +dataset
        +evaluate_person_metrics()
        +filter_and_split_dataset()
        +run_brain_computations()
    }
    class EmbeddingClassifierEngine {
        +clf_macro
        +clf_micro
        +gerar_embeddings_e_treinar()
    }
    class HeatmapInferencer {
        +model_dinov2
        +testar_tres_imagens()
        -_processar_janelas_cascata()
        -non_max_suppression()
    }

    MinioManager <-- CropEngine : persiste crops
    MinioManager <-- EmbeddingClassifierEngine : salva modelos
    FiftyOneManager <-- EmbeddingClassifierEngine : consome embeddings
    MinioManager <-- HeatmapInferencer : baixa modelos e imagens
    CropEngine -- FiftyOneManager : sincroniza labels
```

## 🛠️ Tecnologias Utilizadas
- **PyTorch (CUDA 12.1)**: Inferência do modelo DINOv2 (`dinov2_vitb14`).
- **Voxel51 (FiftyOne)**: Plataforma de curadoria de datasets, *Uniqueness* e clusterização UMAP.
- **MinIO**: Object Storage compatível com S3 para persistência dos crops e artefatos de modelo.
- **MongoDB**: Banco de dados não relacional que armazena os metadados, *ground truths* e *embeddings*.
- **Docker & Docker Compose**: Infraestrutura isolada contendo todos os microsserviços.

## 📂 Estrutura de Diretórios e Volumes (Persistência)
Ao rodar os containers, volumes locais são criados automaticamente para garantir que nenhum processamento seja perdido se o container for desligado:
- `./minio_data_local_folder`: Guarda todos os dados nativos do MinIO (estruturas de bucket).
- `./mongo_data`: Guarda o banco de dados do FiftyOne (embeddings, labels e gráficos UMAP).
- `./Dataset_crops_local`: Arquivos de imagens padrão (`.jpg`) sincronizados para fácil leitura local.
- `./cache_torch`: Evita que o Docker baixe os pesos do DINOv2 novamente a cada build.
- `./dvc_cache`: Mantém o histórico do DVC inalterado.

## 🚀 Como Executar

### 1. Pré-requisitos
- Ter o **Docker** e o **Docker Compose** instalados.
- Ter o **NVIDIA Container Toolkit** configurado para o Docker (necessário para que o PyTorch reconheça a sua GPU no container).

### 2. Configurações
Edite o arquivo `config.yml` para ajustar o *batch size* e a quantidade de threads de acordo com o hardware da sua máquina. O caminho para os arquivos e nomes dos buckets já estão pré-configurados.

### 3. Build e Deploy
Na raiz do projeto, construa as imagens e inicie os serviços em background:

```bash
docker compose build
docker compose up -d
```

### 4. Acompanhando o Processo
Para ver o orquestrador do pipeline trabalhando (crops sendo gerados, inferência na GPU e FiftyOne trabalhando), inspecione os logs do serviço principal:

```bash
docker logs -f dino_tagger_service
```

## 📊 Acessando as Interfaces

Após o processamento finalizar e o script imprimir **"FiftyOne Brain: UMAP concluído!"**, as seguintes interfaces estarão disponíveis no seu navegador web:

- **FiftyOne UI (Dataset e Gráficos UMAP)**: `http://localhost:5151`
- **MinIO UI (Acesso S3 aos Crops)**: `http://localhost:9001` (Credenciais: *pipe_admim / pipe_senha*)

Na interface do FiftyOne, você pode clicar em **Embeddings** para abrir o plot interativo e verificar se classes diferentes estão isoladas em seus próprios clusters na projeção do DINOv2.

## 📝 Modificando o Projeto
Os scripts que executam a lógica de processamento (`start_pipe.py`, pasta `Classes/`) estão atrelados ao container através de **bind mounts** no seu `docker-compose.yml`. Ou seja, caso faça qualquer modificação no código Python, não é necessário fazer um novo `docker compose build`. Basta rodar:

```bash
docker compose restart dinov2_service
```
E o pipeline iniciará uma nova verificação incremental instantaneamente!
