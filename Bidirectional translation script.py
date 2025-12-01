import os # Módulo os para acceder a funciones del sistema operativo
import pathlib # Manejo de rutas de archivos de manera moderna
import numpy # Operaciones con arrays numéricos
import tensorflow # Librería para usar modelos de aprendizaje automático
import transformers # Biblioteca para modelos de lenguaje y procesamiento de texto
import langid # Reconocimiento automático de idiomas

transformers.utils.logging.set_verbosity_error()  # Silenciar mensaje de advertencia

# LISTA DE IDIOMAS SOPORTADOS (30 más hablados)
idiomas_soportados = [
    "chinese", "spanish", "english", "hindi", "arabic", "portuguese", 
    "bengali", "russian", "japanese", "german", "french", "italian",
    "korean", "turkish", "vietnamese", "polish", "dutch", "greek",
    "swedish", "czech", "romanian", "hungarian", "danish", "finnish",
    "slovak", "norwegian", "hebrew", "catalan", "ukrainian", "malay"
]

# FUNCIONES
# Función para detectar idioma del texto
def detectar_idioma(texto_entrada):
    idioma_codigo, confianza_val = langid.classify(texto_entrada)
    
    # Convertir código a nombre completo
    mapeo_idiomas = {
        'zh': 'chinese', 'es': 'spanish', 'en': 'english', 'hi': 'hindi',
        'ar': 'arabic', 'pt': 'portuguese', 'bn': 'bengali', 'ru': 'russian',
        'ja': 'japanese', 'de': 'german', 'fr': 'french', 'it': 'italian',
        'ko': 'korean', 'tr': 'turkish', 'vi': 'vietnamese', 'pl': 'polish',
        'nl': 'dutch', 'el': 'greek', 'sv': 'swedish', 'cs': 'czech',
        'ro': 'romanian', 'hu': 'hungarian', 'da': 'danish', 'fi': 'finnish',
        'sk': 'slovak', 'no': 'norwegian', 'he': 'hebrew', 'ca': 'catalan',
        'uk': 'ukrainian', 'ms': 'malay'
    }
    
    return mapeo_idiomas.get(idioma_codigo, 'unknown')

# Función para generar traducciones del modelo
def f_traducir(modelo_val, texto_entrada, tokenizer_val):
    texto_procesado = tokenizer_val(texto_entrada, 
                                   return_tensors = "tf", 
                                   truncation = True)
    
    traduccion_val = modelo_val.generate(
        input_ids = texto_procesado["input_ids"],
        attention_mask = texto_procesado["attention_mask"],
        num_beams = 4,
        early_stopping = True
    )
    
    texto_traducido = tokenizer_val.decode(
        traduccion_val[0], 
        skip_special_tokens = True
    )
    
    return texto_traducido

# Función para verificar consistencia de nombres de carpetas
def verificar_par_idiomas(carpeta1, carpeta2):
    try:
        idioma1_origen, idioma1_destino = carpeta1.name.split('-')
        idioma2_origen, idioma2_destino = carpeta2.name.split('-')
        
        # Verificar que sean inversos
        return (idioma1_origen == idioma2_destino and 
                idioma1_destino == idioma2_origen and
                idioma1_origen in idiomas_soportados and
                idioma1_destino in idiomas_soportados)
    except:
        return False

# Función para cargar modelos de traducción bidireccional
def cargar_modelos():
    carpeta_lenguajes = pathlib.Path("languages")
    
    # Crear carpeta si no existe
    if not carpeta_lenguajes.exists():
        carpeta_lenguajes.mkdir(exist_ok = True)
        input('Place language folders in "languages" folder and press Enter...')
    
    # Buscar carpetas de idiomas
    carpetas_idiomas = []
    for elemento in carpeta_lenguajes.iterdir():
        if elemento.is_dir() and '-' in elemento.name:
            carpetas_idiomas.append(elemento)
    
    # Verificar que hay al menos 2 carpetas
    if len(carpetas_idiomas) < 2:
        input('Place at least two language folders in "languages" folder and press Enter...')
        return cargar_modelos()  # Recursivo hasta tener modelos
    
    # Tomar las dos primeras carpetas
    carpeta1, carpeta2 = carpetas_idiomas[0], carpetas_idiomas[1]
    
    # Verificar que sean par consistente
    if not verificar_par_idiomas(carpeta1, carpeta2):
        print('Inconsistent language folder names')
        input('Fix folder names and press Enter...')
        return cargar_modelos()  # Recursivo hasta tener modelos válidos
    
    # Cargar ambos modelos
    modelo1 = transformers.TFAutoModelForSeq2SeqLM.from_pretrained(str(carpeta1))
    tokenizer1 = transformers.AutoTokenizer.from_pretrained(str(carpeta1))
    
    modelo2 = transformers.TFAutoModelForSeq2SeqLM.from_pretrained(str(carpeta2))
    tokenizer2 = transformers.AutoTokenizer.from_pretrained(str(carpeta2))
    
    # Determinar dirección de traducción
    idioma1_origen, idioma1_destino = carpeta1.name.split('-')
    
    modelos_config = {
        idioma1_origen: {'modelo': modelo1, 'tokenizer': tokenizer1, 'destino': idioma1_destino},
        idioma1_destino: {'modelo': modelo2, 'tokenizer': tokenizer2, 'destino': idioma1_origen}
    }
    
    return modelos_config

# PUNTO DE PARTIDA
try:
    # Cargar modelos de traducción bidireccional
    modelos_config = cargar_modelos()
    
    print()  # Salto de línea

    # Bucle principal del programa
    while True:
        texto_entrada = input("Input: ").strip()
        
        # Verificar si la entrada está vacía
        if not texto_entrada:
            print()  # Salto de línea
            continue

        # Detectar idioma de entrada
        idioma_entrada = detectar_idioma(texto_entrada)
        
        # Verificar si el idioma detectado está soportado
        if idioma_entrada not in modelos_config:
            print("Language not supported\n")
            continue
        
        # Obtener modelo y tokenizer para el idioma detectado
        config_val = modelos_config[idioma_entrada]
        texto_traducido = f_traducir(
            config_val['modelo'], 
            texto_entrada, 
            config_val['tokenizer']
        )
        
        print(texto_traducido + "\n")

except Exception as e:
    print(f"Error: {str(e)}")
    
    # Detener el programa
    input()