
import subprocess

from Classes.Minio_manager import MinioManager
from Classes.Extractor_data import CropEngine
from Classes.Embedding_engine import EmbeddingClassifierEngine
from Classes.InferenceEngine import HeatmapInferencer
from Classes.FiftyOne_manager import FiftyOneManager
import yaml 
import os

def setup_dvc_pipeline(config):
    """Configura o DVC no seu repo existente sem bagunçar seu .gitignore."""
    # 0. Resolve problema de permissão do Git em volumes Docker
    print("--- Configurando permissões do Git ---")
    subprocess.run(["git", "config", "--global", "--add", "safe.directory", "/app"], check=False)
    # 1. Init DVC (se não houver a pasta .dvc)
    if not os.path.exists(".dvc"):
        print("--- Inicializando DVC no seu repositório ---")
        subprocess.run(["dvc", "init"], check=True)
        # O DVC adiciona automaticamente as pastas rastreadas ao seu .gitignore existente
    
    # 2. Configura o Remote (MinIO) - Pega as credenciais do seu ambiente/Docker
    remote_name = config['dvc'].get('remote_name', 'minio_cache')
    endpoint = os.getenv('S3_ENDPOINT_URL', 'http://minio:9000')
    
    # Adiciona o remote (ignore erro se já existir)
    subprocess.run(["dvc", "remote", "add", "-d", "-f", remote_name, config['dvc']['bucket_cache']], check=True)
    subprocess.run(["dvc", "remote", "modify", remote_name, "endpointurl", endpoint], check=True)
    subprocess.run(["dvc", "remote", "modify", remote_name, "access_key_id", os.getenv('AWS_ACCESS_KEY_ID')], check=True)
    subprocess.run(["dvc", "remote", "modify", remote_name, "secret_access_key", os.getenv('AWS_SECRET_ACCESS_KEY')], check=True)

    # 3. Rastreia as pastas de entrada do seu YAML
    for folder in config['dvc']['tracked_inputs']:
        # Remove a barra do final, se houver, para não quebrar a string
        folder_clean = folder.rstrip('/') 
        if os.path.exists(folder_clean):
            # Verifica o arquivo correto: "Dataset_inicial_teste.dvc"
            if not os.path.exists(f"{folder_clean}.dvc"):
                print(f"--- Começando a rastrear {folder_clean} com DVC ---")
                subprocess.run(["dvc", "add", folder_clean], check=True)
            
def load_config(config_path="config.yml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)
    

def main():
    config = load_config()
    setup_dvc_pipeline(config) # Garante que o setup do DVC está OK
    
    # Remove a barra do final para bater com o nome do arquivo .dvc
    dataset_folder = config['inicial_dataset_path'].rstrip('/') 

    # CHECAGEM DE IDEMPOTÊNCIA
    print(f"--- Verificando status de {dataset_folder}.dvc ---")
    status_process = subprocess.run(["dvc", "status", f"{dataset_folder}.dvc"], capture_output=True, text=True)
    
    # DEFININDO A VARIÁVEL status_output (Faltou esta linha!)
    status_output = status_process.stdout.strip().lower()
    
    # 1. INICIALIZA O MINIO APP PRIMEIRO
    minio_app = MinioManager(
        endpoint_url=os.getenv('S3_ENDPOINT_URL', 'http://localhost:9000'),
        access_key=os.getenv('AWS_ACCESS_KEY_ID', 'pipe_admim'),
        secret_key=os.getenv('AWS_SECRET_ACCESS_KEY', 'pipe_senha')
    )
    
    engine = CropEngine(
        minio_app=minio_app,
        bucket_origem=config['minio']['bucket_inicial_dataset_name'],
        bucket_destino=config['minio']['bucket_croped_dataset_name'],
        max_workers=config['crop_thead_max_workers']  # Lê o número de threads do YAML
    )

    # 2. PREPARA A INFRAESTRUTURA DE BUCKETS (INCLUINDO O DO DVC)
    print("--- Inicializando Infraestrutura de Storage ---")
    nome_bucket_dvc = config['dvc']['bucket_cache'].replace('s3://', '')
    minio_app.preparar_storage(nome_bucket_dvc) # <-- Agora sim, o minio_app já existe
    minio_app.preparar_storage(config['minio']['bucket_inicial_dataset_name'])
    minio_app.preparar_storage(config['minio']['bucket_croped_dataset_name'])
    minio_app.preparar_storage(config['minio']['bucket_embeddings_dataset_name'])

    # 3. LÓGICA DE EXECUÇÃO
    pasta_inicial = config['inicial_dataset_path']
    bucket_origem = config['minio']['bucket_inicial_dataset_name']
    model_folder_name = config['model_folder_name']

    # BLOCO CONDICIONAL CORRIGIDO (Sem o else duplicado no final)
    if "up to date" in status_output:
        print(f"--- NADA MUDOU em {dataset_folder}. Pulando geração de crops. ---")
    else:
        print(f"--- MUDANÇA DETECTADA em {dataset_folder} ---")

        if os.path.exists(pasta_inicial):
            print(f"\n--- Sincronizando dataset local ({pasta_inicial}) com S3 ---")
            minio_app.upload_folder_parallel(bucket_origem, pasta_inicial)
        else:
            print(f"\nPasta local '{pasta_inicial}' não encontrada. Pulando upload.")

        # Lendo o caminho do arquivo .txt ou .names que está no YAML
        caminho_classes_no_s3 = config['names_files_path']
        
        print(f"Buscando mapeamento de classes em: {caminho_classes_no_s3}")
        engine.carregar_classes(caminho_classes_no_s3)
        print(f"Classes carregadas: {engine.classes}")
        minio_app.sync_folder(engine.classes, engine.bucket_destino)
        
        # Inicia o processamento
        engine.processar_dataset(allowed_extensions=config['alowed_extensions'])
        
        # Atualiza o "checkpoint" do DVC e joga pro MinIO (dvc-cache-storage)
        print("--- Atualizando metadados do DVC ---")
        subprocess.run(["dvc", "add", dataset_folder], check=True)
        subprocess.run(["dvc", "push"], check=True) 
        
        # Avisa o Git que o ponteiro mudou
        subprocess.run(["git", "add", f"{dataset_folder}.dvc", ".gitignore"], check=True)
        # Opcional: git commit -m "Auto-update dataset hash"

    # --- NOVO: Sincroniza os crops do S3 para uma pasta local acessível como arquivos reais
    pasta_crops_local = "/app/Dataset_crops_local"
    minio_app.sync_bucket_to_local(config['minio']['bucket_croped_dataset_name'], pasta_crops_local, max_workers=20)

    print("\n--- Inicializando FiftyOne Manager ---")
    fiftyone_manager = FiftyOneManager(dataset_name="dinov2_crops", crops_dir=pasta_crops_local)
    fiftyone_manager.sync_minio_to_fiftyone()
    
    # --- NOVO: Extrai as métricas das Pessoas para ajudar a ajustar o tamanho da Janela Macro
    fiftyone_manager.evaluate_person_metrics()
    
    # --- NOVO: Limpa redundâncias e splita o dataset em treino/validação via Brain
    fiftyone_manager.filter_and_split_dataset()

    treiner_agent = EmbeddingClassifierEngine(
        minio_app=minio_app,
        crop_engine=engine,
        bucket_modelos=config['minio']['bucket_embeddings_dataset_name'],
        batch_size=16, # 16 é um valor seguro para a VRAM da 1060
        model_folder_name=model_folder_name,
        fiftyone_manager=fiftyone_manager
    )
    
    # 4. GERA OS EMBEDDINGS (SE NECESSÁRIO) E TREINA O SVM
    treiner_agent.gerar_embeddings_e_treinar()
    
    # 5. RODA AS COMPUTAÇÕES DO BRAIN (QUALIDADE E UMAP)
    fiftyone_manager.run_brain_computations()

    print("\n" + "="*50)
    print("🚀 INICIANDO TESTE DE INFERÊNCIA AUTOMÁTICO 🚀")
    print("="*50)

    # 1. Definir os caminhos para o teste
    bucket_modelos = 'dinov2-tagged-datasets' 
    model_folder = treiner_agent.model_folder_name
    
    # O bucket com as imagens INTEIRAS (antes do crop)
    bucket_imagens_originais = 'yolo-datasets' 
    
    # 2. Instanciar o Inferencer (agora ele recebe a pasta e carrega os 2 modelos)
    inferencer = HeatmapInferencer(
        minio_app=minio_app,
        bucket_modelos=bucket_modelos,
        model_folder=model_folder,
        batch_size=16 # Mantendo a segurança da GTX 1060
    )

    # 3. Rodar o teste visual da Cascata
    print(f"\n--- Gerando testes visuais em Cascata ---")
    inferencer.testar_tres_imagens(
        bucket_imagens=bucket_imagens_originais,
        num_fotos=3,
        macro_win_size=(224, 448) 
    )

    print("\n✅ Pipeline concluído com sucesso! Verifique os mapas de calor no MinIO.")

if __name__ == "__main__":
    main()