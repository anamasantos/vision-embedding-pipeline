import os
import glob
from tqdm import tqdm
import numpy as np

# Tentar importar fiftyone apenas se estiver instalado, 
# para não quebrar a compilação inicial se ainda não rodou o docker build
try:
    import fiftyone as fo
    import fiftyone.brain as fob
except ImportError:
    fo = None
    fob = None

class FiftyOneManager:
    def __init__(self, dataset_name="dinov2_crops", crops_dir="/data/dinov2-croped-datasets"):
        self.dataset_name = dataset_name
        self.crops_dir = crops_dir
        
        if fo is None:
            print("Aviso: FiftyOne não está instalado. Pulando inicialização.")
            self.dataset = None
            return

        # Carrega o dataset se já existir, senão cria um novo
        if fo.dataset_exists(dataset_name):
            self.dataset = fo.load_dataset(dataset_name)
            print(f"FiftyOne: Dataset '{dataset_name}' carregado.")
        else:
            self.dataset = fo.Dataset(dataset_name)
            self.dataset.persistent = True
            print(f"FiftyOne: Novo dataset '{dataset_name}' criado.")

    def sync_minio_to_fiftyone(self):
        """Varre a pasta local do MinIO e adiciona novas imagens ao FiftyOne."""
        if self.dataset is None:
            return

        print(f"FiftyOne: Sincronizando imagens da pasta {self.crops_dir}...")
        
        # Pega todas as imagens JPG no diretório de crops (e subdiretórios)
        search_pattern = os.path.join(self.crops_dir, "**", "*.jpg")
        image_paths = glob.glob(search_pattern, recursive=True)
        
        # Pega os caminhos já existentes no dataset para não adicionar duplicado
        existing_filepaths = set(self.dataset.values("filepath"))
        
        new_samples = []
        for img_path in image_paths:
            # O caminho absoluto da imagem no volume
            abs_path = os.path.abspath(img_path)
            
            if abs_path not in existing_filepaths:
                # O nome da pasta mãe é a classe (ex: 'pessoa', 'capacete')
                class_name = os.path.basename(os.path.dirname(abs_path))
                
                sample = fo.Sample(filepath=abs_path)
                sample["ground_truth"] = fo.Classification(label=class_name)
                new_samples.append(sample)
        
        if new_samples:
            self.dataset.add_samples(new_samples)
            print(f"FiftyOne: {len(new_samples)} novas imagens sincronizadas.")
        else:
            print("FiftyOne: Dataset já está sincronizado.")

    def evaluate_person_metrics(self):
        """Calcula métricas de dimensão apenas para classes de Pessoa para guiar a janela Macro."""
        if self.dataset is None or len(self.dataset) == 0:
            return

        print("FiftyOne: Calculando metadados das imagens...")
        self.dataset.compute_metadata(skip_failures=True)
        
        # Filtra apenas as classes de pessoa
        view = self.dataset.match(fo.ViewField("ground_truth.label").is_in(["Pessoa", "PessoaPulandoFita"]))
        
        widths = view.values("metadata.width")
        heights = view.values("metadata.height")
        
        widths = [w for w in widths if w is not None]
        heights = [h for h in heights if h is not None]
        
        if not widths or not heights:
            print("FiftyOne: Não foi possível calcular métricas de Pessoa.")
            return
            
        print("\n" + "="*50)
        print("📊 MÉTRICAS DE PESSOA (GUIA PARA JANELA MACRO) 📊")
        print("="*50)
        print(f"Largura (Width)  -> Média: {np.mean(widths):.1f} | Mediana: {np.median(widths):.1f} | Máx: {np.max(widths)}")
        print(f"Altura  (Height) -> Média: {np.mean(heights):.1f} | Mediana: {np.median(heights):.1f} | Máx: {np.max(heights)}")
        print("="*50)

    def filter_and_split_dataset(self):
        """Usa o Brain para remover redundâncias e splitar em Train/Val."""
        if self.dataset is None or len(self.dataset) == 0:
            return

        print("FiftyOne Brain: Calculando Uniqueness (Qualidade)...")
        fob.compute_uniqueness(self.dataset)
        
        # Opcional: remover imagens com uniqueness muito baixo (redundantes)
        # Por exemplo, remover imagens com uniqueness < 0.05
        bad_view = self.dataset.match(fo.ViewField("uniqueness") < 0.05)
        n_bad = len(bad_view)
        if n_bad > 0:
            print(f"FiftyOne Brain: Removendo {n_bad} imagens altamente redundantes.")
            self.dataset.delete_samples(bad_view)

        print("FiftyOne: Realizando split de Treino/Validação (80/20)...")
        # Garante que as tags estão limpas
        self.dataset.untag_samples(["train", "val"])
        
        # Para garantir o balanceamento, podemos iterar sobre as classes e dar split
        # Ou usar um atalho pegando uma view aleatória
        import random
        sample_ids = self.dataset.values("id")
        random.shuffle(sample_ids)
        
        split_idx = int(0.8 * len(sample_ids))
        train_ids = sample_ids[:split_idx]
        val_ids = sample_ids[split_idx:]
        
        train_view = self.dataset.select(train_ids)
        val_view = self.dataset.select(val_ids)
        
        train_view.tag_samples("train")
        val_view.tag_samples("val")
        print(f"FiftyOne: Split concluído. Treino: {len(train_ids)}, Validação: {len(val_ids)}.")

    def get_unprocessed_samples(self):
        """Retorna uma view com as amostras que ainda não possuem embedding."""
        if self.dataset is None:
            return []
        
        # Filtra amostras onde o campo dinov2_embedding não existe (None)
        view = self.dataset.match(fo.ViewField("dinov2_embedding") == None)
        return view

    def update_embeddings(self, sample_ids, embeddings_list):
        """Recebe IDs das amostras e seus respectivos embeddings e salva no Mongo."""
        if self.dataset is None or not sample_ids:
            return
            
        print(f"FiftyOne: Salvando {len(sample_ids)} embeddings no MongoDB...")
        
        for sample_id, emb in zip(sample_ids, embeddings_list):
            sample = self.dataset[sample_id]
            # FiftyOne converte listas numpy para o formato correto automaticamente
            sample["dinov2_embedding"] = emb
            sample.save()

    def run_brain_computations(self):
        """Roda o FiftyOne Brain para gerar UMAP (Visualização)."""
        if self.dataset is None or len(self.dataset) == 0:
            return

        print("FiftyOne Brain: Calculando UMAP (Visualização 2D)...")
        # Gera o gráfico 2D para visualização de clusters na interface web
        # Tenta calcular apenas se as amostras tiverem embedding
        view = self.dataset.exists("dinov2_embedding")
        if len(view) > 0:
            try:
                fob.compute_visualization(
                    view, 
                    embeddings="dinov2_embedding", 
                    method="umap", 
                    brain_key="umap_embeddings"
                )
                print("FiftyOne Brain: UMAP concluído!")
            except Exception as e:
                print(f"FiftyOne Brain Erro UMAP: {e}")

    def get_dataset_for_training(self, is_macro=True, split="train"):
        """Retorna features e labels de acordo com o modelo (Macro/Micro) e split (train/val)."""
        if self.dataset is None:
            return [], []
            
        view = self.dataset.exists("dinov2_embedding").match_tags(split)
        
        if is_macro:
            # Macro: Pessoa vs Fundo_Macro
            view = view.match(fo.ViewField("ground_truth.label").is_in(["Pessoa", "PessoaPulandoFita", "Fundo_Macro"]))
        else:
            # Micro: EPIs + Fundo_Micro (exclui Pessoas e Fundo_Macro)
            view = view.match(~fo.ViewField("ground_truth.label").is_in(["Pessoa", "PessoaPulandoFita", "Fundo_Macro"]))
            
        if len(view) == 0:
            return [], []
        
        embeddings = view.values("dinov2_embedding")
        labels = view.values("ground_truth.label")
        
        return embeddings, labels
