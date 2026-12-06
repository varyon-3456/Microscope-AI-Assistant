# Guía del hackathon · Machine Learning for Microscopy Hackathon 3

Fuente: https://kaliningroup.github.io/mic_hackathon_3/ (revisada el 3-dic-2026; confirma fechas y reglas en la web y en Slack).

## Qué es
Hackathon global multi-sede (híbrido) sobre **IA, machine learning, gemelos digitales y microscopía autónoma** aplicada a microscopía y ciencia de materiales. Equipos interdisciplinarios resuelven problemas reales de imagen, espectroscopía y automatización, con mentores. Organiza el grupo de Sergei Kalinin (Univ. of Tennessee, Knoxville). Sedes en Norteamérica, Europa, Asia y una en Sudamérica (Universidad Mayor de San Simón, Bolivia), más **Online (Global)**.

## Calendario clave
| Fecha | Hito |
|---|---|
| Hasta 6 dic | Cierra el registro para asistir **presencial** |
| Hasta 13 dic | Registro online y formación de equipos (Slack) |
| **14 dic** | Se liberan los **retos** en el tablero Miro |
| **15 dic** | Sesión inaugural |
| 15-16 dic | Trabajo con mentores |
| **17 dic** | Presentaciones finales y entregas |
| 18 dic – ene 2027 | Evaluación del jurado |
| Ene 2027 | Anuncio de ganadores |

Logística: Zoom (charlas) + Slack + Miro. **Los retos concretos no son públicos hasta el 14 de dic**, por eso el proyecto está diseñado para adaptarse (módulos intercambiables).

## Premios relevantes (según la web)
- Quantum Design – Overall Winner: $7,000
- Covalent Award: $5,000 · NTT DATA: $5,000 · Nanosurf: $3,000 · Park Innovation: $3,000
- **Theia Scientific – "Outstanding application of AI to microscopy"**: $1,000
- Zurich Instruments – Mediciones/control cross-correlativos: $1,000
- DECTRIS: $1,000 · JEOL: $1,000 · Asylum – Best AFM/SPM: $1,500
- **MSA Student Council – Mejor equipo estudiantil**: $500 + inscripción MSA 2027
- Anthropic y Constructor Labs figuran como patrocinadores (premio por anunciar)
- Votación popular de pósters

## Cómo este proyecto apunta a los premios
| Capacidad del proyecto | Encaja con |
|---|---|
| Segmentación + medidas + anomalías sobre cualquier imagen | Theia (aplicación de IA a microscopía), premio general |
| **Gemelo digital** (simulador con verdad de terreno) + entrenamiento U-Net sin etiquetar | Tema "digital twins" del evento |
| **Sugerencia de siguientes ROI** (zoom/FOV) a partir del mapa de anomalía | Tema "autonomous microscopy" |
| FFT, periodicidad y espaciado de red (calibrado en nm) | STEM/TEM, materiales, DECTRIS/JEOL |
| Control de calidad de imagen (foco, SNR, saturación) | Instrumentación (Nanosurf, Park, Zurich) |
| Copiloto con **Claude** (métricas + imagen anotada) | Patrocinador Anthropic |
| Exportación CSV/HTML, código abierto | "Open science" del evento |

## Plan sugerido (hasta el 17 dic)
1. **Ya**: registrarte (si quieres sede presencial, cierra el 6 dic; si no, online) y unirte al Slack.
2. **Hasta el 13**: probar con imágenes reales de tu sede/mentores; ajustar parámetros; entrenar el U-Net (`python -m app.ml.train`).
3. **14 dic**: leer los retos en Miro; decidir qué módulo adaptar (p. ej. nuevo detector, otro tipo de imagen, espectros).
4. **15-16**: construir la parte específica del reto sobre este núcleo; pedir feedback a mentores.
5. **17**: demo + README + repo público.

## Guion de demo (3 min)
1. (20 s) Problema: analizar imágenes de microscopía es lento, subjetivo y no escala.
2. (40 s) Subir imagen → segmentación, histograma de tamaños, escala en nm.
3. (40 s) Mapa de anomalías: aglomerado, contaminación, arañazo; ROI sugerido para re-adquirir.
4. (30 s) Imagen de red atómica → FFT, periodicidad hexagonal, espaciado en nm.
5. (30 s) Copiloto: "¿es buena la calidad? ¿cómo mejoro la adquisición?" (Claude con la imagen anotada).
6. (20 s) Gemelo digital + U-Net entrenado sin etiquetas; cierre y hoja de ruta.

## Hoja de ruta (para el pitch)
YOLO/SAM para detección con prompts · lazo cerrado real con un microscopio vía gemelo digital · segmentación 3D/stacks · espectroscopía (EELS/EDS) · fine-tuning con datos del reto · tool-use de Claude para re-ejecutar el pipeline con parámetros sugeridos.

## Límites honestos (decláralos en el jurado)
- Anomalías **no supervisadas**: detecta lo raro respecto al resto de la propia imagen (aglomerados, contaminación, impurezas, artefactos fuertes). Desenfoque local o arañazos muy sutiles pueden pasar desapercibidos.
- El U-Net se entrena con datos **sintéticos**; con imágenes reales conviene afinarlo.
- La métrica de foco es relativa (sin referencia), no absoluta.
