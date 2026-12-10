"""
Dashboard de Análisis de Encuestas - Laboratorio de Física
---------------------------------------------------------
Autores: J. I. Peralta & 🤖 LLMs
Última edición: 03/12/2026

Descripción:
Aplicación web interactiva desarrollada con Streamlit para el análisis de encuestas
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import numpy as np
import unicodedata
import re
from collections import Counter
import html

# --- CONFIGURACIÓN DE DATOS POR DEFECTO ---
# LINK_OFICIAL_ENCUESTA = "https://docs.google.com/spreadsheets/d/1xiz_2A3bWK5vAd6MkCIC0dIXfiMcYqs3UpCQvRtZ1Mg/edit?usp=sharing" # JIP: 2025B
# LINK_OFICIAL_ENCUESTA = "https://docs.google.com/spreadsheets/d/14wzNg71_McoDbpw-yVrYBXQlB9NMuH1W_ATytBw4cJI/edit?usp=sharing" # JIP: 2026A
LINK_OFICIAL_ENCUESTA = "https://docs.google.com/spreadsheets/d/1Qoo9t1qcXXQoyJ61G_-w04p4xk0RLaf0WMG17m_s464/edit?usp=sharing"  # JIP: 2026B
MOSTRAR_FILTRO_DOCENTES = False 


# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(
    page_title="Resultados de la Encuesta del Laboratorio de Física",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto"
)

# --- INICIO DEL PARCHE CSS (VERSIÓN CAMUFLADA) ---
st.markdown("""
    <style>
        /* 1. Arregla el parpadeo (mantiene la barra de scroll vertical siempre) */
        .main {
            overflow-y: scroll;
        }
        
        /* 2. Oculta la línea de decoración superior (arcoíris/roja-amarilla) */
        div[data-testid="stDecoration"] {
            visibility: hidden;
            height: 0px;
            display: none;
        }

        /* 3. (Opcional) Reduce el margen superior para que el título suba un poco */
        .block-container {
            padding-top: 2rem; 
        }

        .mobile-sidebar-hint {
            display: none;
        }

        @media (max-width: 900px) {
            .mobile-sidebar-hint {
                display: block;
                margin: 2px 0 12px;
                color: #87919d;
                font-size: 0.76rem;
                line-height: 1.35;
            }

            .mobile-sidebar-hint-icon {
                margin-right: 4px;
                font-size: 0.85rem;
                font-weight: 700;
            }
        }

        .survey-comments {
            width: 100%;
        }

        .survey-comment-head,
        .survey-response-grid {
            display: grid;
            gap: 16px;
        }

        .survey-comment-head {
            padding: 0 12px 10px;
        }

        .survey-question-desktop,
        .survey-question-mobile {
            color: #006d77;
            font-weight: 700;
            overflow-wrap: anywhere;
        }

        .survey-response {
            padding: 10px 12px 14px;
            border-bottom: 1px solid #e6e9ec;
        }

        .survey-response-index {
            margin-bottom: 4px;
            text-align: center;
            color: #667085;
            font-size: .8rem;
            font-weight: 700;
        }

        .survey-response-meta {
            margin-bottom: 8px;
            color: #667085;
            font-size: .85rem;
        }

        .survey-response-cell {
            min-width: 0;
            overflow-wrap: anywhere;
        }

        .survey-comment-list {
            max-height: 600px;
            overflow-y: auto;
        }

        .survey-question-mobile {
            display: none;
            margin-bottom: 5px;
        }

        @media (max-width: 768px) {
            .survey-comment-head {
                display: none;
            }

            .survey-response {
                margin-bottom: 12px;
                padding: 12px;
                border: 1px solid #d9dee5;
                border-radius: 12px;
            }

            .survey-response-grid {
                grid-template-columns: minmax(0, 1fr) !important;
                gap: 12px;
            }

            .survey-comment-list {
                max-height: none;
                overflow: visible;
            }

            .survey-question-mobile {
                display: block;
            }

            .survey-response-cell + .survey-response-cell {
                padding-top: 10px;
                border-top: 1px solid #eef0f3;
            }
        }
    </style>
""", unsafe_allow_html=True)
# --- FIN DEL PARCHE ---


# JIP: Seguimiento de visitas
if "visita_registrada" not in st.session_state:
    st.session_state.visita_registrada = True
    st.markdown(
        '<img src="https://grapako.goatcounter.com/count?p=/streamlit-dashboard&t=Dashboard+Streamlit" '
        'width="1" height="1" style="opacity:0; position:absolute;" alt="">',
        unsafe_allow_html=True,
    )
    
    
# --- GESTIÓN DE ESTADO ---
INITIAL_FILTERS = {'materia_filter': 'Todas', 'lab_filter': 'Todos', 'car_filter': 'Todas', 'doc_filter': 'Todos'}
for key, value in INITIAL_FILTERS.items():
    if key not in st.session_state:
        st.session_state[key] = value

def reset_filters():
    for key, value in INITIAL_FILTERS.items():
        st.session_state[key] = value

# --- LISTAS Y DICCIONARIOS DE CONFIGURACIÓN ---

DOCENTES_OFICIALES = [
    "Chaparro, Fabiana", "Dragone, Esteban", "Leone, Emiliano", "Merlo, Rafael", 
    "Orozco Gil, Stefanía", "Oviedo, Carla", "Peralta, Juan Ignacio", 
    "Romeo, Martín", "Vieytes, Mariela", "Villalba, Martín", "Tellería, Adrián"
]

NORMALIZACION_DOCENTES = {
    "Esteban Dragone": "Dragone, Esteban", "Rafael Merlo": "Merlo, Rafael",
    "Carla Oviedo": "Oviedo, Carla", "Stefanía Orozco": "Orozco Gil, Stefanía",
    "Stefanía Orozco Gil": "Orozco Gil, Stefanía", "Estefanía Orozco Gil": "Orozco Gil, Stefanía",
    "Orozco Gil, Estefanía": "Orozco Gil, Stefanía", "Juan Ignacio Peralta": "Peralta, Juan Ignacio",
    "Mariela Vieytes": "Vieytes, Mariela", "Martín Villalba": "Villalba, Martín",
    "Emiliano Leone": "Leone, Emiliano", "Emiliano Chaparro": "Chaparro, Fabiana",
    "Fabiana Chaparro": "Chaparro, Fabiana", "Martín Romeo": "Romeo, Martín",
    "Stefanía Orozco": "Orozco Gil, Stefanía", "Adrián Tellería":"Tellería, Adrián"
}

# Mapa de preguntas (Base para buscar columnas conocidas)
PREGUNTA_MAP = {
    'Marca temporal': 'Timestamp',
    'Asistí al': 'Laboratorio',
    'Docentes de Laboratorio': 'Docentes',
    '¿Qué tan fáciles de entender le resultaron las guías de laboratorio?': 'Calif_Guias',
    '¿Le parecieron útiles los videos subidos al aula para explicar las guías de laboratorio?': 'Calif_Videos',
    '¿Cómo evaluaría la coordinación entre los TEMAS tratados en las clases teóricas y en el laboratorio?': 'Calif_Coord_Teoria',
    '¿Le resultaron claras las explicaciones de los docentes del laboratorio en las clases presenciales?': 'Calif_Docentes_Expl',
    '¿Le resultaron útiles las correcciones del docente luego de cada informe?': 'Calif_Correcciones',
    '¿Considera que los conocimientos adquiridos en la cursada de laboratorio le sirvieron para entender de una forma más profunda los fenómenos físicos vistos de forma teórica en la materia?': 'Calif_Impacto_Aprendizaje',
    'Escribí tres  palabras que describan tu experiencia en el laboratorio (NO MAS por favor! y no poner artículos ni preposiciones)': 'Palabras_Clave',
    '¿Qué opinión tenés respecto del uso del aula virtual para manejar la cursada de labo y el material multimedia subido en la misma? En lo posible enumerá pros y contras. ': 'Opinion_Aula_Virtual',
    '¿Qué cosas mejorarías, y qué cosas te parecieron buenas de la cursada de laboratorio?': 'Opinion_Mejoras',
    '¿Qué te pareció la idea de dar una charla para el tercer TP en reemplazo del informe?': 'Opinion_Charla'
}

REVERSE_MAP = {v: k for k, v in PREGUNTA_MAP.items()}


def normalizar_encabezado_pregunta(texto):
    texto = unicodedata.normalize('NFKD', str(texto)).casefold()
    texto = ''.join(caracter for caracter in texto if not unicodedata.combining(caracter))
    return re.sub(r'[^a-z0-9]+', ' ', texto).strip()


PREGUNTA_MAP_NORMALIZADO = {
    normalizar_encabezado_pregunta(pregunta): columna
    for pregunta, columna in PREGUNTA_MAP.items()
}


def etiqueta_pregunta_abierta(columna):
    if columna in REVERSE_MAP:
        return REVERSE_MAP[columna]
    if columna.startswith('Opinion_'):
        return columna[len('Opinion_'):].replace('_', ' ')
    return columna


def mostrar_respuestas(df_comments, display_text_cols, total_comentarios):
    preguntas = [
        (columna, html.escape(etiqueta_pregunta_abierta(columna)))
        for columna in display_text_cols
    ]
    encabezado = ''.join(
        f'<div class="survey-question-desktop">{pregunta}</div>'
        for _, pregunta in preguntas
    )
    columnas_css = f'grid-template-columns: repeat({len(preguntas)}, minmax(0, 1fr));'

    respuestas = []
    for numero_respuesta, (_, row) in enumerate(df_comments.iterrows(), start=1):
        carrera = row.get('Carrera', '')
        laboratorio = row.get('Laboratorio', '')
        carrera = str(carrera) if pd.notna(carrera) else ''
        laboratorio = str(laboratorio) if pd.notna(laboratorio) else ''
        metadatos = ' · '.join(
            dato for dato in (html.escape(carrera), html.escape(laboratorio)) if dato
        )
        celdas = []

        for columna, pregunta in preguntas:
            valor = row.get(columna)
            if pd.notna(valor) and len(str(valor).strip()) > 1:
                respuesta = f'“{html.escape(str(valor).strip())}”'
            else:
                respuesta = '<span class="survey-no-answer">[No responde.]</span>'

            celdas.append(
                '<div class="survey-response-cell">'
                f'<div class="survey-question-mobile">{pregunta}</div>'
                f'<div class="survey-answer">{respuesta}</div>'
                '</div>'
            )

        respuestas.append(
            '<div class="survey-response">'
            f'<div class="survey-response-index">Respuesta {numero_respuesta} de {total_comentarios}</div>'
            f'<div class="survey-response-meta">👤 {metadatos}</div>'
            f'<div class="survey-response-grid" style="{columnas_css}">{"".join(celdas)}</div>'
            '</div>'
        )

    st.markdown(
        '<div class="survey-comments">'
        f'<div class="survey-comment-head" style="{columnas_css}">{encabezado}</div>'
        f'<div class="survey-comment-list">{"".join(respuestas)}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def inferir_periodo_encuesta(fechas):
    fechas_validas = pd.to_datetime(pd.Series(fechas), errors='coerce', dayfirst=True).dropna()
    if fechas_validas.empty:
        return ''

    cantidades = Counter()
    fechas_recientes = {}
    for fecha in fechas_validas:
        periodo = (int(fecha.year), 1 if fecha.month <= 6 else 2)
        cantidades[periodo] += 1
        fechas_recientes[periodo] = max(fechas_recientes.get(periodo, fecha), fecha)

    anio, cuatrimestre = max(
        cantidades,
        key=lambda periodo: (cantidades[periodo], fechas_recientes[periodo], periodo),
    )
    ordinal = '1er' if cuatrimestre == 1 else '2do'
    return f'{ordinal} cuatrimestre de {anio}'


EXPLICACIONES_CARRERA = {
    'Calif_Guias': 
        "Indica si las guías permiten la autonomía del estudiante o si representan una dificultad que requiere gran intervención docente para interpretar la consigna.",
    
    'Calif_Videos': 
        "Un valor alto sugiere que el material asincrónico libera tiempo de clase presencial resolviendo dudas previamente.",
    
    'Calif_Coord_Teoria': 
        "Percepción de sincronía entre teoría y práctica. Valores bajos indican que el alumno asiste sin el marco conceptual necesario.",
    
    'Calif_Docentes_Expl': 
        "Percepción sobre la capacidad del equipo docente para transmitir conceptos complejos y resolver dudas en clase.",
    
    'Calif_Correcciones': 
        "¿El alumno utiliza la corrección para mejorar el siguiente trabajo, o la percibe solo como una penalización?",
    
    'Calif_Impacto_Aprendizaje': 
        "Percepción de si el Laboratorio cumple su función de consolidar los conceptos teóricos, o se percibe como una materia aislada."
}


EXPLICACION_DEFAULT = "Promedio de satisfacción desagregado por carrera."

REFERENCIAS_ESCALA = {
    'Calif_Guias': ('Muy difíciles', 'Muy claras'),
    'Calif_Videos': ('Nada útiles', 'Excelentes'),
    'Calif_Coord_Teoria': ('Los temas no habían sido vistos en las clases teóricas', 'Todos los temas fueron vistos en las clases teóricas'),
    'Calif_Docentes_Expl': ('Nunca se entendía nada', 'Eran siempre claras'),
    'Calif_Correcciones': ('No servían para nada', 'Fueron muy útiles'),
    'Calif_Impacto_Aprendizaje': ('Para nada', 'Absolutamente')
}

# --- FUNCIONES DE CARGA Y PROCESAMIENTO ---

@st.cache_data(ttl=600)
def load_data(file_or_url, is_url=False):
    """Carga datos y normaliza nombres de columnas de forma segura."""
    try:
        df = None
        if is_url:
            url = file_or_url
            if "docs.google.com/spreadsheets" in url:
                if "/edit" in url: url = url.split("/edit")[0] + "/export?format=csv"
                elif "/view" in url: url = url.split("/view")[0] + "/export?format=csv"
            df = pd.read_csv(url)
        else:
            if file_or_url.name.endswith('.csv'): df = pd.read_csv(file_or_url)
            else: df = pd.read_excel(file_or_url)

        df_source = df.copy(deep=True)
        
        # 1. Fusión Robusta de Carreras y Detección de Materia (Física I vs Física II)
        
        # Limpieza inicial de nulos/espacios
        if 'Carrera (F1)' in df.columns:
            df['Carrera (F1)'] = df['Carrera (F1)'].replace(r'^\s*$', np.nan, regex=True)
        if 'Carrera (F2)' in df.columns:
            df['Carrera (F2)'] = df['Carrera (F2)'].replace(r'^\s*$', np.nan, regex=True)

        # Lógica de Materia y Unificación
        if 'Carrera (F1)' in df.columns and 'Carrera (F2)' in df.columns:
            df['Carrera'] = df['Carrera (F1)'].fillna(df['Carrera (F2)'])
            
            # Crear columna Materia basada en dónde está el dato
            # Si tiene dato en F1 es Física I, si no y tiene en F2 es Física II
            df['Materia'] = np.where(df['Carrera (F1)'].notna(), 'Física I', 
                                     np.where(df['Carrera (F2)'].notna(), 'Física II', 'Sin Especificar'))
                                     
        elif 'Carrera (F1)' in df.columns:
            df['Carrera'] = df['Carrera (F1)']
            df['Materia'] = 'Física I'
        elif 'Carrera (F2)' in df.columns:
            df['Carrera'] = df['Carrera (F2)']
            df['Materia'] = 'Física II'
        elif 'Carrera' not in df.columns:
            carrera_candidates = [c for c in df.columns if 'Carrera' in c]
            if carrera_candidates:
                df['Carrera'] = df[carrera_candidates[0]]
            else:
                df['Carrera'] = 'Sin Especificar'
            df['Materia'] = 'Sin Especificar'
        else:
            # Caso fallback si existe 'Carrera' pero no las F1/F2
            if 'Materia' not in df.columns: df['Materia'] = 'Sin Especificar'

        # Limpieza: Eliminar las columnas originales F1/F2 para que no ensucien el análisis de texto
        cols_to_drop = [c for c in ['Carrera (F1)', 'Carrera (F2)'] if c in df.columns]
        if cols_to_drop:
            df.drop(columns=cols_to_drop, inplace=True)

        # 2. Renombrado seguro: tolerar cambios de mayúsculas, acentos,
        # puntuación y espacios en los encabezados sin alterar el texto visible.
        renombres_preguntas = {}
        for columna in df.columns:
            columna_canonica = PREGUNTA_MAP.get(columna)
            if columna_canonica is None:
                columna_canonica = PREGUNTA_MAP_NORMALIZADO.get(
                    normalizar_encabezado_pregunta(columna)
                )
            if columna_canonica is not None:
                renombres_preguntas[columna] = columna_canonica
        df.rename(columns=renombres_preguntas, inplace=True)
        
        # 3. Limpieza de Metadata
        if 'Timestamp' in df.columns: 
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce', dayfirst=True)

        for c in ['Laboratorio', 'Carrera', 'Docentes', 'Materia']:
            if c not in df.columns: df[c] = 'Sin Especificar'
            else: df[c] = df[c].fillna('Sin Especificar').astype(str)

        # Quitar "Laboratorio de" para limpiar los nombres
        if 'Laboratorio' in df.columns:
            df['Laboratorio'] = df['Laboratorio'].str.replace('Laboratorio de ', '', regex=False).str.strip()

        return df, df_source
    except Exception as e:
        if is_url and not file_or_url: return None, None
        st.error(f"Error al cargar datos: {e}")
        return None, None


def identify_columns(df):
    """Identifica automáticamente columnas numéricas (KPIs) y de texto (Opiniones)."""
    numeric_cols = []
    text_cols = []
    
    ignore_cols = [
        'Timestamp', 'Laboratorio', 'Carrera', 'Docentes', 'Materia',
        'Docentes_List', 'Score_Global', 'Carrera (F1)', 'Carrera (F2)'
    ]

    for col in df.columns:
        if col in ignore_cols: continue
        
        # Numérico (Ratings)
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].max() <= 10: numeric_cols.append(col)
        
        # Texto (Opiniones)
        elif pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            # 1. Filtramos nulos
            valid_data = df[col].dropna().astype(str)
            if len(valid_data) == 0: continue
            
            # 2. Criterio de "Riqueza":
            # Si el 80% de las respuestas son únicas, probablemente es texto libre.
            n_unique = valid_data.nunique()
            ratio_unique = n_unique / len(valid_data)
            
            # 3. Criterio de Longitud (reaseguro)
            mean_len = valid_data.str.len().mean()
            
            if ratio_unique > 0.5 and mean_len > 10:
                text_cols.append(col)
                
    return numeric_cols, text_cols


def extract_teachers_from_row(row_str, official_names, mapping_dict):
    found = set()
    row_clean = str(row_str).strip()
    for t in official_names:
        if t in row_clean: found.add(t)
    for variant, official in mapping_dict.items():
        if variant in row_clean: found.add(official)
    if not found and row_clean.lower() not in ['nan', 'sin especificar', '', '0']:
        return [p.strip() for p in row_clean.split(',')]
    return sorted(list(found))


# Lista de Stopwords (Palabras a ignorar). 
# NOTA: Deben estar sin tilde porque el limpiador las quita antes de comparar.
stopwords = {
    'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas',  'tenia', 'algun',
    'y', 'e', 'ni', 'o', 'u', 'de', 'del', 'a', 'al', 'con', 'os', 'alumnos',
    'sin', 'por', 'para', 'en', 'sobre', 'que', 'mi', 'tu', 'su', 'parte',
    'fue', 'muy', 'mas', 'pero', 'todo', 'laboratorio', 'labo', 'año', 'profesores'
}


# Diccionario de Unificación
REPLACEMENTS = {
    # Raíz : [Variantes a reemplazar]
    'acelerada': ['rapido', 'rapida', 'aceleracion', 'frenetica'],
    'aprendizaje': ['aprendizage', 'conocimiento'],
    'buena': ['bueno', 'buenas', 'buen','bien'],
    'cansadora': ['cansador'],
    'colaborativa':['grupal','equipo','colaboracion'],
    'confusa': ['confuso', 'confusas', 'confusos', 'confusion'],
    'desafiante': ['desafio'],
    'desincronizada': ['desarticulada',],
    'desorganizada': ['desorden', 'desorganizado', 'desorganizadas', 'caos','erratica'],
    'didáctica':['didactico'],
    'difícil': ['complejo', 'compleja', 'complicado', 'complicada'],
    'dinámica': ['dinamico','dinamicos', 'dinamismo', 'fluida'],
    'divertida': ['divertido', 'divertidas', 'divertidos'],
    'esclarecedora':['esclarecedor','clara','aclarador','entendible','escalrecedor','escalrecedora',
                        'explicativo', 'ilustrativa','reveladora'],
    'entretenida': ['entretenido', 'entretenidas', 'entretenidos'],
    'enriquecedora':['enriquecera','enriquecedor'],
    'estresante': ['estrs','estres'],
    'exigente': ['estricta', 'intenso', 'esfuerzo', 'presion','laboriosa','laborioso'],
    'integradora': ['integrador'],
    'llevadera':['llevado','llevadero'],
    'útil': ['utiles'],
    'pesada':['pesado'],
    'práctica': ['practica', 'practicos','practico','practicidad', 'aplicativo'],
    'precisa': ['precision','preciso'],
    'organizado': ['organizacion', 'organizada', 'organizadas'],
    'técnica':['tecnica','tecnico'],
    'satisfactoria': ['recompensante'],
    'versátil': [] 
}


def remove_accents(input_str):
    """Elimina tildes y normaliza caracteres (ej: á -> a, ñ -> n)"""
    if not isinstance(input_str, str): return ""
    nfkd_form = unicodedata.normalize('NFKD', input_str)
    return "".join([c for c in nfkd_form if not unicodedata.combining(c)])


def clean_text_for_wordcloud(text):
    """
    Limpieza ligera específica para la nube de palabras.
    Normaliza: Minusculas -> Quita Puntuación -> Quita Acentos -> Diccionario -> Stopwords
    """
    if not isinstance(text, str): return ""
    
    # 1. Minúsculas y limpieza básica de puntuación
    text = text.lower()
    text = re.sub(r'[,.\-;()/!?"]+', ' ', text)
    
    words = text.split()

    # 3. Preparar mapa de reemplazo plano (Variante sin tilde -> Raíz oficial)
    # Se genera dinámicamente desde REPLACEMENTS para eficiencia
    lookup_map = {}
    for root, variants in REPLACEMENTS.items():
        # A. Mapear variantes explícitas
        for v in variants:
            lookup_map[v] = root # v ya viene sin tilde desde el diccionario
        
        # B. AUTO-MAPEO: Agregar la propia raíz sin tilde como variante que apunta a la raíz con tilde
        root_clean = remove_accents(root)
        if root_clean != root:
            lookup_map[root_clean] = root
        
    cleaned_words = []
    for w in words:
        if len(w) < 2: continue
        
        # 3.1 Normalizar palabra actual (Quitar tilde para buscar en diccionario)
        w_clean = remove_accents(w)
        
        if w_clean in stopwords: continue
        
        # 3.2 Buscar reemplazo usando la versión limpia
        final_word = lookup_map.get(w_clean, w)
        
        cleaned_words.append(final_word)
        
    return " ".join(cleaned_words)


def calcular_sentimiento(df_input, text_columns):
    """Calcula sentimiento detectando negaciones antes de adjetivos."""
    if not text_columns: return "Sin datos", "#808080"
    
    # Listas ampliadas
    pos = {'bueno', 'buena', 'buenos', 'buenas', 'excelente', 'excelentes', 'util', 'utiles', 'claro', 
           'clara', 'claras', 'claros', 'mejor', 'mejores', 'bien', 'gusto', 'gustó', 'sirvio', 'sirvió', 
           'aprendizaje', 'dinamica', 'dinámico', 'dinamico', 'correcto', 'correcta', 'interesante', 
           'interesantes', 'llevadero', 'llevadera'}
    neg = {'malo', 'mala', 'malos', 'malas', 'confuso', 'confusa', 'dificil', 'difícil', 'complicado', 
           'complicada', 'tarde', 'desorganizado', 'pesimo', 'pésimo', 'lento', 'lenta', 'poco', 
           'injusto', 'perdido', 'aburrido', 'aburrida', 'tedioso', 'pesado', 'pesada'}
    negators = {'no', 'nunca', 'jamás', 'poco', 'menos', 'nada'}
    
    score = 0; count = 0
    
    for _, row in df_input.iterrows():
        # Unir y limpiar
        full_text = " ".join([str(row[c]) for c in text_columns if c in row and pd.notna(row[c])]).lower()
        # Quitar puntuación básica para tokenizar bien
        full_text = re.sub(r'[.,;!?]+', ' ', full_text)
        
        words = full_text.split()
        row_score = 0
        
        for i, w in enumerate(words):
            val = 1 if w in pos else (-1 if w in neg else 0)
            
            # Chequear negación en la palabra anterior (ventana de 1)
            if val != 0 and i > 0 and words[i-1] in negators:
                val *= -1.5 # Invierte y da peso (ej: "no bueno" -> malo)
            
            row_score += val
            
        # Normalizar el score de la fila entre -3 y 3
        row_score = max(min(row_score, 3), -3)
        if row_score != 0: # Solo contar si hubo algo de sentimiento detectado
            score += row_score
            count += 1
        
    if count == 0: return "Neutro / Sin Texto", "#808080"
    
    avg = score / count
    
    # Umbrales ajustados
    if avg > 0.5: return "Muy Positivo 😄", "#28a745"
    elif avg > 0.1: return "Positivo 🙂", "#90EE90"
    elif avg < -0.5: return "Negativo 😟", "#dc3545"
    elif avg < -0.1: return "Algo Negativo 😐", "#ffc107"
    else: return "Neutro 😐", "#6c757d"


# --- UI PRINCIPAL ---

st.markdown("""
<style>
    .header-container {
        display: flex;
        align-items: center;
        padding-bottom: 20px;
        border-bottom: 2px solid #6c757d;
        margin-bottom: 20px;
    }
    .logo-text {
        font-size: 2.5rem;
        font-weight: 800;
        color: #333;
        margin-right: 15px;
        letter-spacing: -1px;
    }
    .sub-text {
        font-size: 1.2rem;
        color: #555;
    }
    .dept-text {
        font-size: 0.9rem;
        color: #777;
        font-style: italic;
    }
</style>
<div class="header-container">
    <div>
        <span class="logo-text">UNTREF</span>
    </div>
    <div style="margin-left: 15px; border-left: 2px solid #ddd; padding-left: 15px;">
        <div class="sub-text">Universidad Nacional de Tres de Febrero</div>
        <div class="dept-text">Departamento de Ciencia y Tecnología | Laboratorio de Física</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.title("📊 Resultados de la Encuesta del Laboratorio de Física")
subtitulo_periodo = st.empty()
st.markdown(
    '<div class="mobile-sidebar-hint" role="note"><span class="mobile-sidebar-hint-icon" aria-hidden="true">↖</span><span>Fuentes y filtros se abren desde la flecha superior izquierda.</span></div>',
    unsafe_allow_html=True,
)

opciones_fuente = ["📊 Datos Oficiales (Cargados)", "🔗 Pegar Link de Google Sheet", "📂 Subir Archivo (.xlsx / .csv)"]
st.sidebar.header("Fuente de datos")
src = st.sidebar.radio("Fuente de Datos:", opciones_fuente, index=0)

df = df_source = None

if src == "📊 Datos Oficiales (Cargados)":
    if LINK_OFICIAL_ENCUESTA:
        df, df_source = load_data(LINK_OFICIAL_ENCUESTA, is_url=True)
    else:
        st.warning("⚠️ No se ha configurado el link oficial.")
elif src == "📂 Subir Archivo (.xlsx / .csv)":
    up = st.sidebar.file_uploader("Archivo", type=['csv', 'xlsx'])
    if up: df, df_source = load_data(up, False)
else:
    url = st.sidebar.text_input("Link Público:")
    if url: df, df_source = load_data(url, True)

if df is not None and 'Timestamp' in df.columns:
    periodo_encuesta = inferir_periodo_encuesta(df['Timestamp'])
    if periodo_encuesta:
        subtitulo_periodo.caption(periodo_encuesta)

if df is not None:
    # 1. Identificar columnas dinámicamente
    rating_cols, text_cols = identify_columns(df)
    
    # Forzar la inclusión de Palabras_Clave para el sentimiento, aunque sea texto corto
    if 'Palabras_Clave' in df.columns and 'Palabras_Clave' not in text_cols:
        text_cols.append('Palabras_Clave')

    # 2. Procesar Docentes
    if 'Docentes' in df.columns:
        df['Docentes_List'] = df['Docentes'].apply(lambda x: extract_teachers_from_row(x, DOCENTES_OFICIALES, NORMALIZACION_DOCENTES))

    # --- FILTROS ---
    st.sidebar.markdown("---")
    st.sidebar.header("Filtros")
    if st.sidebar.button("🔄 Borrar Filtros", on_click=reset_filters, type="primary"): st.rerun()

    sel_mat = st.sidebar.selectbox("Materia", ['Todas'] + sorted(df['Materia'].unique()), key='materia_filter')
    sel_lab = st.sidebar.selectbox("Laboratorio", ['Todos'] + sorted(df['Laboratorio'].unique()), key='lab_filter')
    sel_car = st.sidebar.selectbox("Carrera", ['Todas'] + sorted(df['Carrera'].unique()), key='car_filter')
    
    # Lógica del Filtro de Docentes (Controlada por MOSTRAR_FILTRO_DOCENTES)
    sel_doc = 'Todos' # Valor por defecto (Sin filtro)
    
    if MOSTRAR_FILTRO_DOCENTES:
        all_docs = set()
        if 'Docentes_List' in df.columns:
            for l in df['Docentes_List']: all_docs.update(l)
        sel_doc = st.sidebar.selectbox("Docente (Presente)", ['Todos'] + sorted(list(all_docs)), key='doc_filter')

    st.sidebar.markdown("---")
    st.sidebar.header("Visualización")
    viz_mode = st.sidebar.radio("Unidad:", ("Porcentaje (%)", "Cantidad Absoluta/Escala"), index=0)
    is_pct = (viz_mode == "Porcentaje (%)")

    # --- APLICAR FILTROS ---
    df_f = df.copy()
    if sel_mat != 'Todas':
        df_f = df_f[df_f['Materia'] == sel_mat]
    if sel_lab != 'Todos':
        df_f = df_f[df_f['Laboratorio'] == sel_lab]
    if sel_car != 'Todas':
        df_f = df_f[df_f['Carrera'] == sel_car]
    if sel_doc != 'Todos' and 'Docentes_List' in df_f.columns:
        df_f = df_f[df_f['Docentes_List'].apply(lambda x: sel_doc in x)]

    # --- KPI & SENTIMIENTO ---
    tot, filt = len(df), len(df_f)
    pct = (filt/tot*100) if tot>0 else 0
    c1, c2 = st.columns(2)
    c1.metric("Encuestas", f"{filt} de {tot}", f"{pct:.1f}% muestra")

    text_cols_manual = ['Opinion_Mejoras', 'Palabras_Clave']
    sent_txt, sent_col = calcular_sentimiento(df_f, text_cols_manual)
    fuentes_sentimiento = [c.replace('Opinion_', '').replace('_', ' ') for c in text_cols_manual]

    with c2:
        st.markdown(f"<div style='background:{sent_col};color:white;padding:10px;border-radius:5px;text-align:center'><b>{sent_txt}</b></div>", unsafe_allow_html=True)
        st.caption(f"Fuentes del análisis: Preg. {' + '.join(fuentes_sentimiento)}.")
    
    st.divider()

    # --- 1. RESUMEN GENERAL ---
    st.markdown("### 📈 Resultado General y Comparativa")
    st.markdown("Promedios de satisfacción total (escala 1 a 5).")
    if rating_cols:
        avgs = df_f[rating_cols].mean()

        col_izq, col_der = st.columns([3, 7])  # ≈ misma proporción 30/70 que .result-columns en la web

        with col_izq:
            for i in range(0, len(rating_cols), 2):
                cols_kpi = st.columns(2)
                for j, col in enumerate(rating_cols[i:i+2]):
                    with cols_kpi[j]:
                        val = avgs[col]

                        nombres_kpi = {
                            'Calif_Guias': 'Claridad de las Guías',
                            'Calif_Videos': 'Utilidad de los Videos',
                            'Calif_Coord_Teoria': 'Coordinación con la Teoría',
                            'Calif_Docentes_Expl': 'Explicación de los Docentes',
                            'Calif_Correcciones': 'Valor de las Correcciones',
                            'Calif_Impacto_Aprendizaje': 'Impacto en el Aprendizaje'
                        }
                        lbl = nombres_kpi.get(col)
                        if lbl is None:
                            lbl = col.replace('Calif_', '').replace('_', ' ')
                        lbl = str(lbl)
                        
                        if pd.isna(val):
                            d_val = "Sin datos"
                        else:
                            d_val = f"{(val/5)*100:.0f}%" if is_pct else f"{val:.2f}"
                        st.metric(lbl, d_val)

        with col_der:
            df_f['Score_Global'] = df_f[rating_cols].mean(axis=1)
            career_global = df_f.groupby('Carrera')['Score_Global'].agg(['mean', 'count']).reset_index().sort_values('mean', ascending=True)
            
            if is_pct:
                career_global['Display'] = (career_global['mean'] / 5) * 100
                x_ax = 'Display'; x_title = "% Satisfacción Global"; txt_fmt = '.1f'; txt_suf = '%'
                range_x = [0, 110]
            else:
                career_global['Display'] = career_global['mean']
                x_ax = 'Display'; x_title = "Promedio General (1-5)"; txt_fmt = '.2f'; txt_suf = ''
                range_x = [1, 5.8] 
                
            career_global['Label'] = career_global.apply(lambda x: f"{x['Carrera']} (N={int(x['count'])})", axis=1)
            
            fig_global = px.bar(career_global, y='Label', x=x_ax, text=x_ax, orientation='h', 
                        color=x_ax, color_continuous_scale='Teal',
                        title="Satisfacción global por carrera")
            fig_global.update_traces(texttemplate='%{text:' + txt_fmt + '}' + txt_suf, textposition='outside', hoverinfo='skip', hovertemplate=None)
            fig_global.update_layout(
                xaxis=dict(range=range_x, title=x_title),
                yaxis_title=None,
                height=400,
                margin=dict(l=185, r=65, t=48, b=55),
                title_font_size=15,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_global, use_container_width=True, key="global_chart")

    st.divider()

    # --- 2. DETALLE POR PREGUNTA ---
    st.markdown("### 📝 Resultado Detallado por Pregunta")
    
    for col in rating_cols:
        title = REVERSE_MAP.get(col, col)
        st.subheader(f"📌 {title}")
        
        # --- A. Contexto Pedagógico (Movido al inicio) ---
        exp = EXPLICACIONES_CARRERA.get(col, EXPLICACION_DEFAULT)
        st.markdown(f"<p style='margin:0 0 10px; padding:0; color:#667085; font-size:0.9rem;'>💡 {exp}</p>", unsafe_allow_html=True)

        # --- B. Referencias de Escala (Debajo de la explicación) ---
        if col in REFERENCIAS_ESCALA:
            min_txt, max_txt = REFERENCIAS_ESCALA[col]
            st.markdown(f"""
            <div style="font-size: 0.9em; color: #555; margin-bottom: 20px; margin-top: -10px;">
                <b>Extremos:</b> <span style="color: #d9534f; font-weight: bold;">1</span>: {min_txt} &nbsp;&nbsp;⟶&nbsp;&nbsp;
                <span style="color: #28a745; font-weight: bold;">5</span>: {max_txt}
            </div>
            """, unsafe_allow_html=True)
        
        # --- C. Gráficos ---
        c_left, c_right = st.columns([1, 1])
        
        with c_left:
            # Gráfico Izquierdo: Distribución General (Eje fijo 1-5)
            cnt = df_f[col].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).reset_index()
            cnt.columns = ['Puntaje', 'Valor']
            
            y_val = 'Valor'
            if is_pct:
                tot_v = cnt['Valor'].sum()
                cnt['Pct'] = (cnt['Valor']/tot_v*100).fillna(0) if tot_v > 0 else 0
                y_val = 'Pct'; y_title = "%"; y_max = 115; txt_t = '%{y:.1f}%'
            else:
                y_title = "Votos"; y_max = (cnt['Valor'].max() * 1.2) if cnt['Valor'].max() > 0 else 10; txt_t = '%{y}'
            
            fig1 = px.bar(cnt, x='Puntaje', y=y_val, text=y_val, title=f"Distribución ({y_title})",
                          color=y_val, color_continuous_scale='Blues')
            
            fig1.update_traces(texttemplate=txt_t, textposition='outside')
            
            fig1.update_layout(
                yaxis=dict(range=[0, y_max], title=y_title),
                xaxis=dict(
                    title="Puntaje",
                    tickmode='array',
                    tickvals=[1, 2, 3, 4, 5] 
                ),
                height=350
            )
            st.plotly_chart(fig1, use_container_width=True, key=f"dist_{col}")

        with c_right:
            # Gráfico Derecho: Desglose por Carrera
            cg = df_f.groupby('Carrera')[col].agg(['mean', 'count']).reset_index().sort_values('mean', ascending=True)
            
            if is_pct:
                cg['Val'] = (cg['mean']/5)*100
                x_rng = [0, 115]; fmt = '.1f'; suf = '%'; t_suf = "(% Satisfacción)"
            else:
                cg['Val'] = cg['mean']
                x_rng = [1, 5.8]; fmt = '.2f'; suf = ''; t_suf = "(Escala 1-5)"
                
            cg['Lbl'] = cg.apply(lambda x: f"{x['Carrera']} (N={int(x['count'])})", axis=1)
            
            fig2 = px.bar(cg, y='Lbl', x='Val', text='Val', orientation='h',
                          title=f"Promedio por Carrera {t_suf}",
                          color='Val', color_continuous_scale='Teal')
            fig2.update_traces(texttemplate='%{text:'+fmt+'}'+suf, textposition='outside')
            fig2.update_layout(xaxis=dict(range=x_rng), yaxis_title=None, height=350)
            st.plotly_chart(fig2, use_container_width=True, key=f"comp_{col}")
            
        st.divider()

    # --- 3. COMENTARIOS ---
    st.markdown("### ☁️ Comentarios y Opiniones")
    
    # Nube (Exclusiva de Palabras Clave)
    cloud_col = 'Palabras_Clave'
    WORD_CLOUD_PALETTES = {
        'Pastel': ['#7c3aed', '#a21caf', '#be185d', '#c2410c', '#a16207', '#4d7c0f', '#15803d', '#0f766e', '#0369a1', '#4338ca'],
        'Viridis': ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#d4e21a'],
        'Tropical': ['#e63946', '#f77f00', '#fcbf49', '#06a77d', '#118ab2', '#073b4c', '#d62828', '#f77f00', '#fcbf49', '#06a77d']
    }
    if cloud_col in df_f.columns:
        raw_txt = " ".join(df_f[cloud_col].dropna().astype(str))
        txt_cloud = clean_text_for_wordcloud(raw_txt)
        if len(txt_cloud) > 10:
            c_tit, c_pal = st.columns([4, 1])
            with c_tit:
                st.markdown("#### Palabras Clave Globales")
                st.caption("Consigna: 'Escribí tres palabras que describan tu experiencia en el laboratorio'")
            with c_pal:
                palette_choice = st.selectbox("Colores", list(WORD_CLOUD_PALETTES.keys()), index=0)

            # Mismo criterio que drawWordCloud() en app.js: contamos nosotros las
            # palabras (sin bigramas), tomamos las 300 más frecuentes, y coloreamos
            # por frecuencia relativa de CADA palabra, no por el font_size interno de wordcloud.
            counts = Counter(txt_cloud.split())
            top_words = counts.most_common(300)
            colors = WORD_CLOUD_PALETTES[palette_choice]
            max_count = top_words[0][1]
            min_count = top_words[-1][1]

            word_color = {}
            for word, count in top_words:
                idx = round((count - min_count) / max(1, max_count - min_count) * (len(colors) - 1))
                word_color[word] = colors[max(0, min(len(colors) - 1, idx))]

            def cloud_color_func(word=None, font_size=None, position=None, orientation=None, random_state=None, **kwargs):
                return word_color.get(word, colors[0])

            wc = WordCloud(
                width=1200, height=400, background_color='white',
                max_words=300, collocations=False, stopwords=set(),
                color_func=cloud_color_func, random_state=42
            ).generate_from_frequencies(dict(top_words))

            fig, ax = plt.subplots(figsize=(12, 4))
            ax.imshow(wc); ax.axis("off")
            plt.close(fig)
            st.pyplot(fig)
    
    st.divider()

    # Opiniones en columnas alineadas para escritorio y tarjetas para móvil
    st.markdown("#### Opiniones")
    
    # Identificar columnas de texto que NO son palabras clave
    display_text_cols = [c for c in text_cols if c != 'Palabras_Clave']
    
    if display_text_cols:
        # 1. Forzamos .copy() para romper el vínculo con el original y evitar errores de ordenamiento
        df_comments = df_f.dropna(subset=display_text_cols, how='all').copy()
        
        c_sort, c_limit = st.columns([1, 1])
        with c_sort: sort_mode = st.selectbox("Ordenar por:", ["Últimos", "Longitud (Texto)"])
        with c_limit: limit_mode = st.selectbox("Mostrar:", [10, 20, "Todos"], index=2)

        if not df_comments.empty:
            # 2. Lógica de Ordenamiento Explícita
            if sort_mode == "Últimos" and 'Timestamp' in df_comments.columns:
                df_comments = df_comments.sort_values('Timestamp', ascending=False)
            
            elif sort_mode == "Longitud (Texto)":
                # Calculamos longitud sumando todos los caracteres de las columnas de texto
                df_comments['largo_total'] = df_comments[display_text_cols].fillna("").astype(str).sum(axis=1).str.len()
                
                # Ordenamos usando esa columna nueva
                df_comments = df_comments.sort_values('largo_total', ascending=False)

            # 3. Límite (aplicado SIEMPRE después de ordenar)
            total_comentarios = len(df_comments)
            if limit_mode != "Todos": 
                df_comments = df_comments.head(int(limit_mode))
            
            st.caption("Desplácese verticalmente para recorrer las respuestas.")

            mostrar_respuestas(
                df_comments,
                display_text_cols,
                total_comentarios,
            )

        else:
            st.info("No hay comentarios disponibles.")
    else:
        st.info("No se detectaron columnas de comentarios en este archivo.")

    st.divider()
    

    st.download_button(
        "⬇️ Exportar CSV (filtros actuales)",
        data=df_source.loc[df_f.index].to_csv(index=False, sep=';').encode('utf-8-sig'),
        file_name="encuesta_laboratorio_filtrada.csv",
        mime="text/csv",
        key="download_filtered_csv",
        type="secondary",
    )

    with st.expander("📂 Ver Base de Datos (Filtros actuales)"):
        st.dataframe(df_f)

elif src == "📂 Subir Archivo (.xlsx / .csv)":
    st.info("Sube un archivo del formulario para comenzar.")
elif src == "🔗 Pegar Link de Google Sheet":
    st.info("Pega el link arriba.")

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: grey; padding-top: 20px;">
    <p>Desarrollado por: <b>J. I. Peralta</b> & <b>🤖 LLMs</b> | Última edición: 10/12/2026</p>
    <p>
        <a href="mailto:jperalta@untref.edu.ar" style="color: grey; text-decoration: none;">📧 jperalta@untref.edu.ar</a> · 
        <a href="https://www.linkedin.com/in/juaniperalta/" style="color: grey; text-decoration: none;">🔗 LinkedIn</a>
    </p>
</div>
""", unsafe_allow_html=True)

