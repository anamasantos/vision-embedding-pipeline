
from concurrent.futures import ThreadPoolExecutor
import os
import torch
from torchvision import transforms
from PIL import Image
import io
import numpy as np
import pandas as pd
from sklearn.svm import SVC
import joblib
from tqdm import tqdm
# from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings

class EmbeddingClassifierEngine:
    def __init__(self, minio_app, crop_engine,bucket_modelos, batch_size,model_folder_name, fiftyone_manager=None):
        self.minio = minio_app
        self.CropEngine=crop_engine
        self.bucket_modelos = bucket_modelos
        self.batch_size = batch_size
        self.model_folder_name = model_folder_name
        self.fiftyone_manager = fiftyone_manager

        # Configuração da GTX 1060 (CUDA)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"--- Inicializando DinoV2 no dispositivo: {self.device} ---")
        
        # Carrega o modelo DinoV2 (o 'small' é perfeito para a GTX 1060)
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(self.device)
        self.model.eval() # Modo de inferência
        
        # Transformações obrigatórias do DinoV2
        self.transform = transforms.Compose([
            # Redimensiona direto para 224x224 sem cortar nada das bordas
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def _obter_lista_de_arquivos(self):
        """Lista todos os crops e separa por classe (pasta)."""
        print(f"Mapeando crops no bucket '{self.CropEngine.bucket_destino}'...")
        arquivos = self.minio.list_files(self.CropEngine.bucket_destino)
        
        # Filtra apenas imagens válidas
        imagens = [f for f in arquivos if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Total de {len(imagens)} crops encontrados para extração.")
        return imagens
    
    def _salvar_confusion_matrix_minio(self, y_true, y_pred, classes_ordenadas, nome_modelo):
        print("--- Gerando e salvando Matriz de Confusão ---")
        cm = confusion_matrix(y_true, y_pred, labels=classes_ordenadas)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=classes_ordenadas, 
                    yticklabels=classes_ordenadas)
        plt.title('Matriz de Confusão - DinoV2 + SVM')
        plt.ylabel('Real')
        plt.xlabel('Predito')
        plt.tight_layout()

        # Salva a imagem em um buffer de memória
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        
        # Define o nome do arquivo com timestamp para não sobrescrever
        nome_arquivo = f"{self.model_folder_name}/confusion_matrix_{nome_modelo}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.png"
        
        # Upload para o MinIO
        self.minio.s3_client.put_object(
            Bucket=self.bucket_modelos, # Nomeado
            Key=nome_arquivo,                      # Nomeado
            Body=buf,                             # Nomeado
            ContentType='image/png'               # Nomeado
        )
        print(f"Matriz de confusão salva em: {nome_arquivo}")
        plt.close()

    def gerar_embeddings_e_treinar(self):
        print(f"\n--- Processando inferências pelo FiftyOne ---")
        
        if self.fiftyone_manager is None:
            print("Erro: fiftyone_manager não foi fornecido.")
            return

        view_unprocessed = self.fiftyone_manager.get_unprocessed_samples()
        
        if view_unprocessed is not None and len(view_unprocessed) > 0:
            filepaths = view_unprocessed.values("filepath")
            sample_ids = view_unprocessed.values("id")
            
            X_global = []
            print(f"FiftyOne: Encontradas {len(filepaths)} novas imagens para inferência.")
            
            def process_single_img(img_path):
                try:
                    img = Image.open(img_path).convert('RGB')
                    return self.transform(img)
                except Exception as e: 
                    print(f"Erro em {img_path}: {e}")
                    return None

            chunk_size = self.batch_size * 4
            pbar = tqdm(total=len(filepaths), desc="Inferindo Novos Embeddings", unit="img")

            valid_sample_ids = []

            for i_c in range(0, len(filepaths), chunk_size):
                chunk_paths = filepaths[i_c : i_c + chunk_size]
                chunk_ids = sample_ids[i_c : i_c + chunk_size]
                
                with ThreadPoolExecutor(max_workers=10) as executor:
                    tensors_chunk = list(executor.map(process_single_img, chunk_paths))
                
                valid_tensors = []
                for t, sid in zip(tensors_chunk, chunk_ids):
                    if t is not None:
                        valid_tensors.append(t)
                        valid_sample_ids.append(sid)
                
                if valid_tensors:
                    self.model.eval()
                    with torch.inference_mode():
                        for j in range(0, len(valid_tensors), self.batch_size):
                            batch_data = valid_tensors[j : j + self.batch_size]
                            input_batch = torch.stack(batch_data).to(self.device)
                            features = self.model(input_batch)
                            X_global.extend(features.cpu().numpy().tolist())
                
                pbar.update(len(chunk_paths))
            pbar.close()
            
            self.fiftyone_manager.update_embeddings(valid_sample_ids, X_global)
        else:
            print("FiftyOne: Nenhuma nova imagem para inferir. Utilizando cache do MongoDB.")

        # --- Treinamento MACRO ---
        print("\nFiftyOne: Buscando embeddings salvos para treinamento MACRO...")
        X_macro_train, y_macro_train = self.fiftyone_manager.get_dataset_for_training(is_macro=True, split="train")
        X_macro_val, y_macro_val = self.fiftyone_manager.get_dataset_for_training(is_macro=True, split="val")

        if len(set(y_macro_train)) >= 2:
            self._treinar_e_avaliar_svm(X_macro_train, y_macro_train, X_macro_val, y_macro_val, "macro")
        else:
            print("Erro: Classes insuficientes para treinar o modelo Macro (Pessoa vs Fundo).")

        # --- Treinamento MICRO ---
        print("\nFiftyOne: Buscando embeddings salvos para treinamento MICRO (EPIs)...")
        X_micro_train, y_micro_train = self.fiftyone_manager.get_dataset_for_training(is_macro=False, split="train")
        X_micro_val, y_micro_val = self.fiftyone_manager.get_dataset_for_training(is_macro=False, split="val")

        if len(set(y_micro_train)) >= 2:
            self._treinar_e_avaliar_svm(X_micro_train, y_micro_train, X_micro_val, y_micro_val, "micro")
        else:
            print("Erro: Classes insuficientes para treinar o modelo Micro (EPIs).")

    def _treinar_e_avaliar_svm(self, X_train, y_train, X_val, y_val, nome_modelo):
        print(f"\n--- Iniciando SVM {nome_modelo.upper()} (Treino em {len(X_train)} amostras, Val: {len(X_val)}) ---")
        X_train_np = np.array(X_train)
        y_train_np = np.array(y_train)
        X_val_np = np.array(X_val)
        y_val_np = np.array(y_val)

        clf = SVC(kernel='rbf', probability=True, class_weight='balanced', verbose=True)
        clf.fit(X_train_np, y_train_np)

        y_pred = clf.predict(X_val_np)
        print(f"\nRelatório de Classificação ({nome_modelo.upper()}):\n", classification_report(y_val_np, y_pred))
        
        self._salvar_confusion_matrix_minio(y_val_np, y_pred, classes_ordenadas=clf.classes_, nome_modelo=nome_modelo)
        self._salvar_modelo_minio(clf, nome_modelo)

    def _salvar_modelo_minio(self, classificador, nome_modelo):
        """Salva o modelo treinado direto na memória e manda pro MinIO."""
        print(f"--- Exportando modelo {nome_modelo} para o MinIO ---")
        buffer = io.BytesIO()
        joblib.dump(classificador, buffer)
        
        modelo_bytes = buffer.getvalue()
        caminho_modelo = f"{self.model_folder_name}/svm_dinov2_{nome_modelo}.pkl"
        
        self.minio.upload_memory_object(self.bucket_modelos, caminho_modelo, modelo_bytes)
        print(f"Modelo SVM salvo com sucesso em: {self.bucket_modelos}/{caminho_modelo}")