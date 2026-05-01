import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import cv2
import io
import os
import joblib
import random
import time  # <-- IMPORTANTE: Adicionado para as métricas de tempo
from concurrent.futures import ThreadPoolExecutor

def non_max_suppression(boxes, scores, labels, iou_threshold=0.3):
    """Implementação simples de NMS para agrupar bboxes sobrepostas."""
    if len(boxes) == 0:
        return [], [], []

    boxes = np.array(boxes)
    scores = np.array(scores)
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]

    return boxes[keep].tolist(), scores[keep].tolist(), [labels[i] for i in keep]

class HeatmapInferencer:
    def __init__(self, minio_app, bucket_modelos, model_folder, batch_size=32, device='cuda'):
        self.minio = minio_app
        self.bucket_modelos = bucket_modelos
        self.model_folder = model_folder
        self.batch_size = batch_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 1. Carregar os DOIS modelos SVM (Macro e Micro)
        path_macro = f"{model_folder}/svm_dinov2_macro.pkl"
        print(f"--- Baixando classificador MACRO de {bucket_modelos}/{path_macro} ---")
        svm_macro_bytes = self.minio.download_file(bucket_modelos, path_macro)
        self.clf_macro = joblib.load(io.BytesIO(svm_macro_bytes))
        self.classes_macro = list(self.clf_macro.classes_)

        path_micro = f"{model_folder}/svm_dinov2_micro.pkl"
        print(f"--- Baixando classificador MICRO de {bucket_modelos}/{path_micro} ---")
        svm_micro_bytes = self.minio.download_file(bucket_modelos, path_micro)
        self.clf_micro = joblib.load(io.BytesIO(svm_micro_bytes))
        self.classes_micro = list(self.clf_micro.classes_)
        
        # 2. Inicializar DinoV2
        print(f"--- Inicializando DinoV2 para Inferência ({self.device}) ---")
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(self.device)
        self.model.eval()

        self.transform = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def testar_tres_imagens(self, bucket_imagens, num_fotos=3, **kwargs):
        """Pega imagens aleatórias, gera heatmap e bbox para todas as classes encontradas."""
        print(f"\nBuscando imagens aleatórias em {bucket_imagens}...")
        todos_arquivos = self.minio.list_files(bucket_imagens)
        imagens = [f for f in todos_arquivos if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not imagens:
            print("Nenhuma imagem encontrada para teste.")
            return

        selecionadas = random.sample(imagens, min(num_fotos, len(imagens)))
        pasta_modelo = self.model_folder
        
        for img_key in selecionadas:
            print(f"\n--- Processando Imagem de Teste (Cascata): {img_key} ---")
            
            # Chama a função principal de cascata
            res = self._processar_janelas_cascata(bucket_imagens, img_key, **kwargs)
            img_macro_heat, img_bbox_full, person_crops = res
            
            nome_base = os.path.basename(img_key).split('.')[0]
            
            # 1. Salva o Heatmap de Pessoa (Macro)
            self.salvar_resultado_minio(img_macro_heat, self.bucket_modelos, 
                                        f"{pasta_modelo}/testes/macro_heat_{nome_base}.jpg")
            
            # 2. Salva a imagem final com BBoxes unificadas
            self.salvar_resultado_minio(img_bbox_full, self.bucket_modelos, 
                                        f"{pasta_modelo}/testes/bbox_full_{nome_base}.jpg")
            
            # 3. Salva os crops individuais de cada pessoa com seu heatmap de EPIs
            for i, p_crop in enumerate(person_crops):
                self.salvar_resultado_minio(p_crop, self.bucket_modelos, 
                                            f"{pasta_modelo}/testes/crops/{nome_base}_p{i}_epi_heat.jpg")

    def _get_dinov2_embeddings(self, patches):
        """Roda um batch de patches na GPU com DINOv2."""
        embeddings_all = []
        with torch.inference_mode():
            for i in range(0, len(patches), self.batch_size):
                batch = torch.stack(patches[i : i + self.batch_size]).to(self.device)
                features = self.model(batch).cpu().numpy()
                embeddings_all.extend(features)
        return np.array(embeddings_all)

    def _processar_janelas_cascata(self, bucket_imagens, img_key, 
                                   macro_win_size=(224, 224), macro_stride=112, 
                                   micro_wins=[50, 80], micro_stride_ratio=0.5, 
                                   threshold_macro=0.80, threshold_micro=0.85):
        """Realiza a inferência em Cascata com Multi-Escala e NMS."""
        tempo_inicio_total = time.time()
        
        mw_w, mw_h = macro_win_size

        img_bytes = self.minio.download_file(bucket_imagens, img_key)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        img_cv2 = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        img_bbox_draw = img_cv2.copy() 
        H, W, _ = img_cv2.shape

        # Estruturas para Heatmap Macro (Pessoas)
        macro_heat_raw = np.zeros((H, W), dtype=np.float32)
        macro_heat_count = np.zeros((H, W), dtype=np.float32)

        # ==========================================
        # PASSO 1: MACRO (Procurando Pessoas)
        # ==========================================
        print(f"[{img_key}] Iniciando Passo 1: MACRO Scan...")
        tempo_inicio_macro = time.time()
        
        macro_patches, macro_coords = [], []
        for y in range(0, max(1, H - mw_h + 1), macro_stride):
            for x in range(0, max(1, W - mw_w + 1), macro_stride):
                patch = pil_img.crop((x, y, x + mw_w, y + mw_h))
                macro_patches.append(self.transform(patch))
                macro_coords.append((x, y))
                
        # Inferência Macro
        macro_embs = self._get_dinov2_embeddings(macro_patches)
        macro_probs = self.clf_macro.predict_proba(macro_embs)
        
        macro_boxes = []
        macro_scores = []
        macro_labels = []

        for (x, y), prob_row in zip(macro_coords, macro_probs):
            best_idx = np.argmax(prob_row)
            best_class = self.classes_macro[best_idx]
            best_prob = prob_row[best_idx]
            
            if best_prob > threshold_macro and best_class in ["Pessoa", "PessoaPulandoFita"]:
                macro_boxes.append([x, y, x + mw_w, y + mw_h])
                macro_scores.append(best_prob)
                macro_labels.append(best_class)
                
                # Alimenta o Heatmap Macro
                macro_heat_raw[y:y+mw_h, x:x+mw_w] += best_prob
                macro_heat_count[y:y+mw_h, x:x+mw_w] += 1

        # Processa o Heatmap Macro para retorno
        macro_heat_norm = np.divide(macro_heat_raw, macro_heat_count, out=np.zeros_like(macro_heat_raw), where=macro_heat_count!=0)
        macro_heat_norm = cv2.normalize(macro_heat_norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        macro_heat_color = cv2.applyColorMap(macro_heat_norm, cv2.COLORMAP_JET)
        macro_heat_color[macro_heat_norm <= 10] = [0, 0, 0]
        overlay_macro_heat = cv2.addWeighted(img_cv2, 0.7, macro_heat_color, 0.5, 0)

        # --- NOVO: Extração de regiões via contornos do Heatmap (Blobs) ---
        # Isso gera bboxes que se ajustam melhor ao formato real da pessoa no heatmap
        macro_heat_thresh = cv2.threshold(macro_heat_norm, 40, 255, cv2.THRESH_BINARY)[1]
        contours, _ = cv2.findContours(macro_heat_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        pessoas_encontradas = []
        for cnt in contours:
            px, py, pw, ph = cv2.boundingRect(cnt)
            if pw > 30 and ph > 60: # Filtro de tamanho mínimo
                pessoas_encontradas.append((px, py, px + pw, py + ph, "Pessoa", 0.95))
                
        tempo_fim_macro = time.time()
        print(f"Macro concluído em {tempo_fim_macro - tempo_inicio_macro:.2f}s. Detectadas {len(pessoas_encontradas)} regiões via Blobs.")

        # ==========================================
        # PASSO 2: MICRO (Global Batch Inference)
        # ==========================================
        tempo_inicio_micro = time.time()
        
        person_crops_diagnostics = []
        all_micro_boxes = []
        all_micro_scores = []
        all_micro_labels = []

        if pessoas_encontradas:
            print(f"[{img_key}] Iniciando Passo 2: MICRO Scan Global (Paralelizado)...")
            
            # 1. Coleta TODOS os patches de TODAS as pessoas primeiro
            total_micro_patches = []
            total_micro_meta = [] # (mx, my, m_win, p_idx)

            for p_idx, (px1, py1, px2, py2, _, _) in enumerate(pessoas_encontradas):
                # Desenha a pessoa na imagem full
                cv2.rectangle(img_bbox_draw, (px1, py1), (px2, py2), (255, 0, 0), 2)
                
                for m_win in micro_wins:
                    m_stride = int(m_win * micro_stride_ratio)
                    for my in range(py1, py2 - m_win + 1, m_stride):
                        for mx in range(px1, px2 - m_win + 1, m_stride):
                            patch = pil_img.crop((mx, my, mx + m_win, my + m_win))
                            total_micro_patches.append(self.transform(patch))
                            total_micro_meta.append((mx, my, m_win, p_idx))
            
            # 2. Roda Inferência Global (Máximo proveito da GPU)
            if total_micro_patches:
                micro_embs = self._get_dinov2_embeddings(total_micro_patches)
                micro_probs = self.clf_micro.predict_proba(micro_embs)
                
                # Estruturas para heatmaps locais por classe (para separar capacete de luva no mesmo heatmap)
                # Usaremos um heatmap por classe por pessoa
                per_person_class_heatmaps = {p_idx: {cls: {"raw": np.zeros((h-y, x2-x1), dtype=np.float32), 
                                                           "count": np.zeros((h-y, x2-x1), dtype=np.float32)} 
                                                    for cls in self.classes_micro}
                                            for p_idx, (x1, y, x2, h, _, _) in enumerate(pessoas_encontradas)}

                for (mx, my, m_win, p_idx), prob_row in zip(total_micro_meta, micro_probs):
                    best_idx = np.argmax(prob_row)
                    best_class = self.classes_micro[best_idx]
                    best_prob = prob_row[best_idx]
                    
                    if best_prob > threshold_micro and best_class != "Fundo_Micro":
                        # Alimenta o heatmap LOCAL da classe específica do p_idx
                        px1, py1, _, _ = pessoas_encontradas[p_idx][:4]
                        lx, ly = mx - px1, my - py1
                        per_person_class_heatmaps[p_idx][best_class]["raw"][ly:ly+m_win, lx:lx+m_win] += best_prob
                        per_person_class_heatmaps[p_idx][best_class]["count"][ly:ly+m_win, lx:lx+m_win] += 1

                # 3. Finaliza os diagnósticos e extrai BBoxes via Blobs
                for p_idx, (px1, py1, px2, py2, _, _) in enumerate(pessoas_encontradas):
                    p_crop_diagnostico = img_cv2[py1:py2, px1:px2].copy()
                    
                    for cls_name, h_info in per_person_class_heatmaps[p_idx].items():
                        if np.any(h_info["count"] > 0):
                            # Gera heatmap normalizado para esta classe nesta pessoa
                            c_heat = np.divide(h_info["raw"], h_info["count"], out=np.zeros_like(h_info["raw"]), where=h_info["count"]!=0)
                            c_heat_norm = cv2.normalize(c_heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                            
                            # Overlay visual no crop (cor acumulada)
                            c_heat_color = cv2.applyColorMap(c_heat_norm, cv2.COLORMAP_JET)
                            c_heat_color[c_heat_norm <= 20] = [0, 0, 0]
                            p_crop_diagnostico = cv2.addWeighted(p_crop_diagnostico, 0.8, c_heat_color, 0.4, 0)

                            # EXTRAÇÃO DE BBOX VIA BLOBS (Heatmap Verification)
                            # Só desenha bbox se a região tiver densidade suficiente
                            thresh = cv2.threshold(c_heat_norm, 50, 255, cv2.THRESH_BINARY)[1]
                            cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            
                            for c in cnts:
                                bx, by, bw, bh = cv2.boundingRect(c)
                                if bw > 10 and bh > 10: # Filtro de ruído
                                    # Desenha na imagem principal (full)
                                    gx1, gy1 = px1 + bx, py1 + by
                                    gx2, gy2 = gx1 + bw, gy1 + bh
                                    cv2.rectangle(img_bbox_draw, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
                                    
                                    txt = f"{cls_name}"
                                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                                    cv2.rectangle(img_bbox_draw, (gx1, gy1 - th - 5), (gx1 + tw, gy1), (0, 255, 0), -1)
                                    cv2.putText(img_bbox_draw, txt, (gx1, gy1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

                    person_crops_diagnostics.append(p_crop_diagnostico)

        tempo_fim_micro = time.time()
        print(f"Micro concluído em {tempo_fim_micro - tempo_inicio_micro:.2f}s.")

        # --- FIM DA MARCAÇÃO DE TEMPO ---
        tempo_total = time.time() - tempo_inicio_total
        print(f"Tempo Total do Processo Cascata: {tempo_total:.2f}s")

        # Carimba as métricas no canto
        texto_metricas = f"Macro: {tempo_fim_macro - tempo_inicio_macro:.2f}s | Micro: {tempo_fim_micro - tempo_inicio_micro:.2f}s | Total: {tempo_total:.2f}s"
        
        for img in [img_bbox_draw, overlay_macro_heat]:
            cv2.rectangle(img, (10, 10), (700, 50), (0, 0, 0), -1)
            cv2.putText(img, texto_metricas, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return overlay_macro_heat, img_bbox_draw, person_crops_diagnostics

    def salvar_resultado_minio(self, imagem_cv2, bucket_destino, caminho_arquivo):
        is_success, buffer = cv2.imencode(".jpg", imagem_cv2)
        if is_success:
            io_buf = io.BytesIO(buffer)
            self.minio.s3_client.put_object(
                Bucket=bucket_destino,
                Key=caminho_arquivo,
                Body=io_buf.getvalue(),
                ContentType='image/jpeg'
            )
            print(f"Salvo no MinIO: {bucket_destino}/{caminho_arquivo}")