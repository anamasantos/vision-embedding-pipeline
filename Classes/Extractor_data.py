import os
from abc import ABC, abstractmethod
import glob
from tqdm import tqdm
import cv2
import hashlib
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
            list(
                tqdm(
                    executor.map(self._processar_item_unico, imagens_para_processar), 
                    total=len(imagens_para_processar), 
                    desc="Gerando Crops",
                    mininterval=0.0005
                )
            )
                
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
            
            bboxes_ocupados = []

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
                
                bboxes_ocupados.append((x1, y1, x2, y2))

                # Crop (com proteção de bordas)
                crop = img[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
        
                if crop.size == 0: continue

                success, buffer = cv2.imencode(".jpg", crop)
                if success:
                    conteudo_crop = buffer.tobytes()
                    # GERAR UM HASH DO CROP
                    hash_crop = hashlib.md5(conteudo_crop).hexdigest()
                    
                    # O NOME DO ARQUIVO AGORA É O HASH
                    # Assim, mesmo que mude a ordem no TXT, o arquivo gerado terá o mesmo nome
                    destino = f"{nome_classe}/{hash_crop}.jpg"
                    
                    # Opcional: Verificar se já existe no MinIO antes de subir
                    # Isso economiza banda de upload
                    self.minio.upload_memory_object(self.bucket_destino, destino, conteudo_crop)
                    
            # 5. GERAR CROPS DE FUNDO (BACKGROUND) - 2 ETAPAS: Macro e Micro
            tipos_fundo = [
                {"label": "Fundo_Macro", "w": 224, "h": 448, "quantidade": 10},
                {"label": "Fundo_Micro", "w": 80, "h": 80, "quantidade": 10}
            ]
            
            import random
            for t_fundo in tipos_fundo:
                fundos_gerados = 0
                for _ in range(50): # tentativas_max
                    if fundos_gerados >= t_fundo["quantidade"]:
                        break
                    
                    fw, fh = t_fundo["w"], t_fundo["h"]
                    if w <= fw or h <= fh:
                        break
                        
                    rx1 = random.randint(0, w - fw)
                    ry1 = random.randint(0, h - fh)
                    rx2 = rx1 + fw
                    ry2 = ry1 + fh
                    
                    sobrepoe = False
                    for (ox1, oy1, ox2, oy2) in bboxes_ocupados:
                        if not (rx2 <= ox1 or rx1 >= ox2 or ry2 <= oy1 or ry1 >= oy2):
                            sobrepoe = True
                            break
                            
                    if not sobrepoe:
                        crop_fundo = img[ry1:ry2, rx1:rx2]
                        if crop_fundo.size > 0:
                            success, buffer = cv2.imencode(".jpg", crop_fundo)
                            if success:
                                conteudo_crop = buffer.tobytes()
                                hash_crop = hashlib.md5(conteudo_crop).hexdigest()
                                destino = f"{t_fundo['label']}/{hash_crop}.jpg"
                                self.minio.upload_memory_object(self.bucket_destino, destino, conteudo_crop)
                                fundos_gerados += 1

        except Exception as e:
            print(f"Erro ao processar {img_key}: {e}")