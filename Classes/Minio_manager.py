import os
import boto3
from botocore.config import Config # <--- ADICIONE ESTA LINHA AQUI
import concurrent.futures
from tqdm import tqdm
from botocore.exceptions import ClientError

class MinioManager:
    def __init__(self, endpoint_url, access_key, secret_key):
        boto_config = Config(
            max_pool_connections=50,
            retries={
                'max_attempts': 10,  # Tenta até 10 vezes antes de dar erro
                'mode': 'standard'
            }
        )
        self.s3_client = boto3.client(
            's3',
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=boto_config
        )

    def preparar_storage(self, bucket_name):
        """Verifica se o bucket existe e cria caso não exista."""
        try:
            self.s3_client.head_bucket(Bucket=bucket_name)
            print(f"Bucket '{bucket_name}' já existe.")
        except ClientError as e:
            # Verifica se o erro é especificamente "Not Found" (404)
            error_code = e.response.get('Error', {}).get('Code')
            if error_code == '404':
                self.s3_client.create_bucket(Bucket=bucket_name)
                print(f"Bucket '{bucket_name}' criado com sucesso.")
            else:
                print(f"Erro inesperado ao acessar bucket '{bucket_name}': {e}")

    def upload_memory_object(self, bucket_name, file_name, data):
        """Ideal para salvar crops do OpenCV (bytes) diretamente da memória para o MinIO."""
        try:
            self.s3_client.put_object(Bucket=bucket_name, Key=file_name, Body=data)
            # print(f"Objeto '{file_name}' salvo com sucesso no bucket '{bucket_name}'.")
        except Exception as e:
            print(f"Erro ao salvar objeto na memória: {e}")

    def _upload_unico(self, caminho_completo, bucket_name, caminho_no_s3):
        """Método auxiliar interno para subir um único arquivo com checagem (Delta)."""
        try:
            # 1. Verifica se já existe
            self.s3_client.head_object(Bucket=bucket_name, Key=caminho_no_s3)
            # print(f"Ignorado: '{caminho_no_s3}' já existe.") # Comentado para não poluir o terminal
        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code')
            if error_code == '404':
                # print(f"Subindo novo: {caminho_no_s3}...")
                self.s3_client.upload_file(caminho_completo, bucket_name, caminho_no_s3)
            else:
                print(f"Erro ao checar '{caminho_no_s3}': {e}")
        except Exception as e:
            print(f"Erro inesperado no arquivo '{caminho_no_s3}': {e}")

    def upload_folder_parallel(self, bucket_name, pasta_local, max_workers=10):
        """Faz o upload de uma pasta inteira usando múltiplas threads simultâneas."""
        print(f"Iniciando varredura na pasta '{pasta_local}'...")
        
        # 1. Mapeia todos os arquivos que precisam ser enviados
        arquivos_para_subir = []
        for root, dirs, files in os.walk(pasta_local):
            for file in tqdm(files, desc="Processando arquivos"):
                caminho_completo = os.path.join(root, file)
                caminho_no_s3 = os.path.relpath(caminho_completo, pasta_local).replace("\\", "/")
                arquivos_para_subir.append((caminho_completo, bucket_name, caminho_no_s3))

        total_arquivos = len(arquivos_para_subir)
        print(f"Total de {total_arquivos} arquivos encontrados. Iniciando upload com {max_workers} threads...")

        # 2. Executa o upload em paralelo
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submete as tarefas para as threads (rápido, sem barra aqui)
            futuros = [
                executor.submit(self._upload_unico, caminho_comp, bucket, caminho_s3)
                for caminho_comp, bucket, caminho_s3 in arquivos_para_subir
            ]
            
            # Aguarda a conclusão e aqui sim atualiza a barra a cada arquivo que termina!
            for futuro in tqdm(concurrent.futures.as_completed(futuros), total=total_arquivos, desc="Upload em andamento",mininterval=0.005,maxinterval=0.5):
                try:
                    futuro.result() # Levanta exceções caso alguma thread tenha falhado
                except Exception as exc:
                    print(f"\nUma thread gerou uma exceção: {exc}")
                    
        print("\nUpload paralelo finalizado com sucesso!")

    def download_file(self, bucket_name, file_name):
        """Baixa o arquivo do MinIO diretamente para a memória."""
        try:
            response = self.s3_client.get_object(Bucket=bucket_name, Key=file_name)
            data = response['Body'].read()
            # print(f"Arquivo '{file_name}' baixado com sucesso do bucket '{bucket_name}'.")
            return data
        except Exception as e:
            print(f"Erro ao baixar arquivo: {e}")
            return None
    
    def download_folder(self, bucket_name, s3_prefix, local_dir):
        """
        Baixa todos os arquivos de um prefixo (pasta) do MinIO para o disco local.
        Usa paginação para suportar datasets com mais de 1.000 imagens.
        """
        try:
            # Garante que o diretório base local exista
            os.makedirs(local_dir, exist_ok=True)

            paginator = self.s3_client.get_paginator('list_objects_v2')
            pages = paginator.paginate(Bucket=bucket_name, Prefix=s3_prefix)

            for page in pages:
                # Verifica se a página está vazia (ex: pasta não existe)
                if 'Contents' not in page:
                    continue
                
                for obj in page['Contents']:
                    s3_key = obj['Key']
                    
                    # O MinIO às vezes cria objetos de "diretório" (terminam com '/')
                    # Nós ignoramos isso para não tentar baixar uma pasta como se fosse um arquivo
                    if s3_key.endswith('/'):
                        continue

                    # Calcula o caminho relativo para manter a estrutura original de subpastas
                    # Ex: se o prefixo é 'dataset/' e a chave é 'dataset/classe_A/img.jpg',
                    # o caminho relativo será 'classe_A/img.jpg'
                    if s3_prefix:
                        caminho_relativo = os.path.relpath(s3_key, s3_prefix)
                    else:
                        caminho_relativo = s3_key

                    # Define onde o arquivo será salvo localmente
                    caminho_local_final = os.path.join(local_dir, caminho_relativo)

                    # Cria as subpastas localmente, se necessário
                    os.makedirs(os.path.dirname(caminho_local_final), exist_ok=True)

                    # Faz o download direto para o disco
                    print(f"Baixando: {s3_key} -> {caminho_local_final}...")
                    self.s3_client.download_file(bucket_name, s3_key, caminho_local_final)
                    
            print(f"Download da pasta '{s3_prefix}' para '{local_dir}' concluído com sucesso!")
        except Exception as e:
            print(f"Erro ao baixar a pasta: {e}")

    def sync_bucket_to_local(self, bucket_name, local_dir, max_workers=10):
        """
        Sincroniza os arquivos de um bucket S3 para uma pasta local, 
        baixando apenas os arquivos que ainda não existem localmente.
        Utiliza múltiplas threads para ser muito rápido.
        """
        try:
            os.makedirs(local_dir, exist_ok=True)
            print(f"\n--- Sincronizando bucket '{bucket_name}' para '{local_dir}' ---")
            
            # 1. Lista todos os objetos no bucket
            arquivos_para_baixar = []
            paginator = self.s3_client.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=bucket_name):
                if 'Contents' not in page: continue
                for obj in page['Contents']:
                    if obj['Key'].endswith('/'): continue
                    
                    caminho_local = os.path.join(local_dir, obj['Key'])
                    # Se o arquivo não existe localmente, adiciona na fila de download
                    if not os.path.exists(caminho_local):
                        arquivos_para_baixar.append((obj['Key'], caminho_local))
            
            if not arquivos_para_baixar:
                print("Todos os crops já estão sincronizados localmente!")
                return
                
            print(f"Encontrados {len(arquivos_para_baixar)} novos crops para baixar do MinIO.")
            
            # 2. Função worker para download individual
            def worker(item):
                s3_key, destino_local = item
                os.makedirs(os.path.dirname(destino_local), exist_ok=True)
                self.s3_client.download_file(bucket_name, s3_key, destino_local)

            # 3. Executa downloads em paralelo
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                list(
                    tqdm(
                        executor.map(worker, arquivos_para_baixar), 
                        total=len(arquivos_para_baixar), 
                        desc="Baixando novos crops",
                        mininterval=0.01
                    )
                )
            print("Sincronização concluída com sucesso!\n")
        except Exception as e:
            print(f"Erro na sincronização do bucket para local: {e}")

    def list_files(self, bucket_name, prefix=""):
            """Lista todos os arquivos dentro de um bucket/prefixo."""
            arquivos = []
            try:
                paginator = self.s3_client.get_paginator('list_objects_v2')
                for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
                    if 'Contents' in page:
                        for obj in page['Contents']:
                            if not obj['Key'].endswith('/'):  # Ignora "pastas virtuais"
                                arquivos.append(obj['Key'])
                return arquivos
            except Exception as e:
                print(f"Erro ao listar arquivos: {e}")
                return []
            
    def sync_folder(self,classes,bucket_destino):
        """Cria a estrutura de pastas (classes) no bucket de destino."""
        print(f"Sincronizando estrutura de pastas no bucket: {bucket_destino}")
        
        for i, nome in classes.items():
            folder_name = f'{nome}/'
            try:
                self.s3_client.put_object(
                    Bucket=bucket_destino, 
                    Key=folder_name
                )
                print(f"  [+] Pasta garantida: {folder_name}")
            except Exception as e:
                print(f"  [-] Erro ao criar pasta {folder_name}: {e}")