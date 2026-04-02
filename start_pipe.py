from Classes.extractor import ExtractorEmbeeding
from Classes.dino_extractor import DinoDNAExtractor
from Classes.dino_tagger import DinoTagger
def main():
    source_folder = 'Dataset_inicial_teste'
    destination_folder = 'Dataset_teste'
    names_files_path = 'Dataset_inicial_teste/obj.names'

    # extractor = ExtractorEmbeeding(source_folder, destination_folder, names_files_path)
    # print("Preparando strutura de pastas....")
    # extractor.get_embedings_labels(names_files_path)
    # extractor.create_exemplos_folder()
    # print("Gerando as imagens de exemplo ...")
    # extractor.populate_exemplos_folder()
    # print("Processo concluído com sucesso!\nO DinoV2 está pronto obter embeddings das imagens de exemplo geradas.")

    dna_maker = DinoDNAExtractor()

    dna_maker.generate_centroids(destination_folder, 'Model_pkl/banco_dna738.pkl')

    dinotg=DinoTagger('Model_pkl/banco_dna738.pkl')
    img_path = 'Captura de tela de 2026-03-25 21-49-04.png'  # Substitua pelo caminho da imagem que deseja testar
    label, score = dinotg.tag_image(img_path)
    print(f"Imagem: {img_path} -> Classe Predita: {label} com score de similaridade: {score:.4f}")


if __name__ == "__main__":
    main()

