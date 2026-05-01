import os
import cv2
import numpy as np
# Importações das suas classes organizadas
from .Classes.extractor import ExtractorEmbeeding
from .Classes.dino_extractor import DinoDNAExtractor
from .Classes.dino_detector_puro import DinoPureDetector # NOVO

def main():
    # --- CONFIGURAÇÕES DO PIPELINE ---
    source_folder = 'Dataset_inicial_teste'
    destination_folder = 'Dataset_inicial_teste/exemplos'
    names_files_path = 'Dataset_inicial_teste/obj.names'
    PKL_NAME = 'Model_pkl/banco_dna.pkl'
    
    # Imagem de teste para o detector puro
    IMAGEM_TESTE = 'Dataset_inicial_teste/imagens_novas/teste_fabrica.jpg'
    CLASSE_PARA_DETECTAR = 'Capacete' # Classe alvo

    # Garante que a pasta Model_pkl exista
    os.makedirs('Model_pkl', exist_ok=True)

    # =========================================================
    # ESTÁGIO 1: Preparação de Dados (YOLO Crops)
    # =========================================================
    print("\n--- INICIANDO ESTÁGIO 1: EXTRAÇÃO DE CROPS ---")
    extractor = ExtractorEmbeeding(source_folder, destination_folder, names_files_path)
    print("Criando estrutura de pastas...")
    extractor.create_exemplos_folder()
    print("Popolando pastas com crops (YOLO)...")
    extractor.populate_exemplos_folder()
    print("Amostragem concluída!")

    # =========================================================
    # ESTÁGIO 2: Geração do Banco de DNA Robust (DINOv2 Base)
    # =========================================================
    print("\n--- INICIANDO ESTÁGIO 2: GERAÇÃO DE DNA ROBUSCO (DINOv2) ---")
    # Instanciamos o extrator com o modelo BASE (768D) e Augmentation
    # num_augmentations=5 gera 5 versões alteradas de cada foto
    dna_maker = DinoDNAExtractor(model_type='dinov2_vitb14', num_augmentations=5)
    print(f"Gerando DNAs para as classes em {destination_folder}...")
    dna_maker.generate_centroids(destination_folder, PKL_NAME)
    print(f"Banco de DNA Robusto salvo com sucesso em: {PKL_NAME}")

    # =========================================================
    # ESTÁGIO 3: Detecção "Pura" na Imagem Completa (One-Shot)
    # =========================================================
    print("\n--- INICIANDO ESTÁGIO 3: DETECÇÃO PURA (ONE-SHOT) ---")
    # Instanciamos o Detector Puro com o mesmo PKL gerado
    detector = DinoPureDetector(PKL_NAME, model_type='dinov2_vitb14')
    
    # Threshold de 0.80 é rigoroso para pegar o DNA exato
    bboxes, heatmap = detector.detect(IMAGEM_TESTE, CLASSE_PARA_DETECTAR, threshold=0.80)

    # -- VISUALIZAÇÃO DO RESULTADO --
    if bboxes:
        img_visualizacao = cv2.imread(IMAGEM_TESTE)
        
        # Desenhar as Bboxes na imagem
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(img_visualizacao, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_visualizacao, CLASSE_PARA_DETECTAR, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Salvar o resultado visual
        save_path = f'Model_pkl/deteccao_{CLASSE_PARA_DETECTAR}.jpg'
        cv2.imwrite(save_path, img_visualizacao)
        print(f"Visualização da detecção salva em: {save_path}")
        
        # Opcional: Salvar o Heatmap para análise
        heatmap_img = (heatmap * 255).astype(np.uint8)
        cv2.imwrite(f'Model_pkl/heatmap_{CLASSE_PARA_DETECTAR}.jpg', heatmap_img)
        print(f"Mapa de calor salvo em: Model_pkl/heatmap_{CLASSE_PARA_DETECTAR}.jpg")
    else:
        print(f"Nenhum objeto da classe '{CLASSE_PARA_DETECTAR}' foi detectado.")

    print("\n✅ Pipeline concluído com sucesso!")

if __name__ == "__main__":
    main()