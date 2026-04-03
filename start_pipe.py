
from Classes.Minio_manager import MinioManager
from Classes.Extractor_data import CropEngine
import yaml 
import os


def load_config(config_path="config.yml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)
    

def main():
    config = load_config()
    minio_app = MinioManager(
        endpoint_url=os.getenv('S3_ENDPOINT_URL', 'http://localhost:9000'),
        access_key=os.getenv('AWS_ACCESS_KEY_ID', 'pipe_admim'),
        secret_key=os.getenv('AWS_SECRET_ACCESS_KEY', 'pipe_senha')
    )

    # 3. Preparar a infraestrutura criando os buckets dinamicamente lidos do YAML
    print("--- Inicializando Infraestrutura de Storage ---")
    minio_app.preparar_storage(config['minio']['bucket_inicial_dataset_name'])
    minio_app.preparar_storage(config['minio']['bucket_croped_dataset_name'])
    minio_app.preparar_storage(config['minio']['bucket_embeddings_dataset_name'])

    # 4. (Opcional) Fazer o upload do dataset inicial, se a pasta local existir
    pasta_inicial = config['inicial_dataset_path']
    bucket_origem = config['minio']['bucket_inicial_dataset_name']

    if os.path.exists(pasta_inicial):
        print(f"\n--- Sincronizando dataset local ({pasta_inicial}) com S3 ---")
        minio_app.upload_folder_parallel(bucket_origem, pasta_inicial)
    else:
        print(f"\nPasta local '{pasta_inicial}' não encontrada. Pulando upload.")

    engine = CropEngine(
            minio_app=minio_app,
            bucket_origem=config['minio']['bucket_inicial_dataset_name'],
            bucket_destino=config['minio']['bucket_croped_dataset_name'],
            max_workers=config['crop_thead_max_workers']  # Lê o número de threads do YAML
        )

    # Lendo o caminho do arquivo .txt ou .names que está no YAML
    caminho_classes_no_s3 = config['names_files_path']
    
    print(f"Buscando mapeamento de classes em: {caminho_classes_no_s3}")
    engine.carregar_classes(caminho_classes_no_s3)
    print(f"Classes carregadas: {engine.classes}")
    minio_app.sync_folder(engine.classes, engine.bucket_destino)
    # Inicia o processamento
    engine.processar_dataset(allowed_extensions=config['alowed_extensions'])
    

if __name__ == "__main__":
    main()