import os
from abc import ABC, abstractmethod
import glob
from tqdm import tqdm
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

class ExtractorData(ABC):
    def carregar_classes(self, caminho_arquivo_names):
        pass

class CropEngine(ExtractorData):
    def __init__(self, minio_app, bucket_origem, bucket_destino,max_workers=10):
        self.minio = minio_app
        self.bucket_origem = bucket_origem
        self.bucket_destino = bucket_destino
        self.classes = {}
        self.max_workers = max_workers # Número de threads para processamento paralelo

    def carregar_classes(self, caminho_arquivo_names):
        """Busca o arquivo de nomes no bucket e gera o dicionário de classes."""
        # O download_file já traz os bytes direto do MinIO
        dados = self.minio.download_file(self.bucket_origem, caminho_arquivo_names)
        
        if dados:
            # Decodifica e limpa espaços extras/linhas vazias
            linhas = [linha.strip() for linha in dados.decode('utf-8').split('\n') if linha.strip()]
            
            # Gera o dicionário: {0: 'pessoa', 1: 'carro', ...}
            self.classes = {i: nome for i, nome in enumerate(linhas)}
            
            print(f"--- Sucesso: {len(self.classes)} classes carregadas ---")
            for id_cls, nome in self.classes.items():
                print(f" ID {id_cls}: {nome}")
        else:
            print(f"ERRO CRÍTICO: Não foi possível carregar as classes de '{caminho_arquivo_names}'")

    def processar_dataset(self, allowed_extensions=['.jpg', '.png']):
        """Lista arquivos, filtra por extensões permitidas e processa."""
        print(f"--- Iniciando processamento do bucket: {self.bucket_origem} ---")
        
        # 1. Lista TUDO no bucket (ou em um prefixo específico se desejar)
        todos_arquivos = self.minio.list_files(self.bucket_origem)
        
        # 2. Filtra apenas as imagens baseadas na lista do YAML
        imagens_para_processar = [
            f for f in todos_arquivos 
            if any(f.lower().endswith(ext.lower()) for ext in allowed_extensions)
        ]
        
        print(f"Encontradas {len(imagens_para_processar)} imagens para extração.")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Usamos list() para forçar a execução do generator do map
            list(tqdm(executor.map(self._processar_item_unico, imagens_para_processar), 
                      total=len(imagens_para_processar), desc="Gerando Crops"))
                
    def _processar_item_unico(self, img_key):
        """Processo in-memory: Imagem + TXT -> Crops -> S3"""
        try:
            # 1. Baixa a Imagem (apenas uma vez)
            img_bytes = self.minio.download_file(self.bucket_origem, img_key)
            if not img_bytes: return

            # 2. Localiza e tenta baixar o TXT correspondente
            base_path = img_key.rsplit('.', 1)[0]
            txt_key = f"{base_path}.txt"
            txt_data = self.minio.download_file(self.bucket_origem, txt_key)
            
            if not txt_data:
                # print(f"Aviso: Sem anotação para {img_key}")
                return

            # 3. Decode Imagem
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None: return
            h, w, _ = img.shape

            # 4. Processa as anotações
            linhas = txt_data.decode('utf-8').strip().split('\n')
            nome_img_base = os.path.basename(base_path)

            for i, linha in enumerate(linhas):
                partes = linha.split()
                if len(partes) < 5: continue
                
                cls_id = int(partes[0])
                nome_classe = self.classes.get(cls_id, f"class_{cls_id}")

                # Cálculo de coordenadas
                cx, cy, bw, bh = map(float, partes[1:5])
                x1 = int((cx - bw/2) * w)
                y1 = int((cy - bh/2) * h)
                x2 = int((cx + bw/2) * w)
                y2 = int((cy + bh/2) * h)

                # Crop (com proteção de bordas)
                crop = img[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                
                if crop.size == 0: continue

                # 5. Encode e Upload
                success, buffer = cv2.imencode(".jpg", crop)
                if success:
                    destino = f"{nome_classe}/{nome_img_base}_{i}.jpg"
                    # Usamos o método de memória para ser rápido
                    self.minio.upload_memory_object(self.bucket_destino, destino, buffer.tobytes())
        except Exception as e:
            print(f"Erro ao processar {img_key}: {e}")