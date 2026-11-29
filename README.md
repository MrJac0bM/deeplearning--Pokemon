# Identificador de Pokémon

Modelo EfficientNetB0 y aplicación web local para clasificar imágenes de Pokémon.

## Descargar e instalar

Clona el repositorio y prepara el entorno desde una terminal:

```bash
git clone https://github.com/MrJac0bM/deeplearning--Pokemon.git
cd deeplearning--Pokemon
python3 -m venv .venv
source .venv/bin/activate
python -m pip install tensorflow matplotlib
```

También puedes descargar **Code → Download ZIP** en GitHub, descomprimirlo y ejecutar los pasos desde `python3 -m venv .venv` dentro de la carpeta extraída. En Windows (PowerShell), activa el entorno con `.\.venv\Scripts\Activate.ps1` y usa `python` si `python3` no está disponible. El repositorio no incluye un archivo de dependencias.

## Preparar y ejecutar el modelo

`modelo_final/` incluye `clases.txt` y `modelo.weights.h5`, pero no `modelo.keras`, archivo que usan el servidor y el comando de predicción. Genera este archivo una vez desde la raíz del proyecto:

```bash
python -c "import sys; from pathlib import Path; sys.path.insert(0, 'python'); from efficientnet import construir_efficientnet; p=Path('modelo_final'); n=len((p/'clases.txt').read_text(encoding='utf-8').splitlines()); m,_=construir_efficientnet(n, pesos=None); m.load_weights(p/'modelo.weights.h5'); m.save(p/'modelo.keras')"
```

Para clasificar una imagen JPG o PNG desde la terminal:

```bash
python python/predecir.py --imagen ruta/a/imagen.png
```

El resultado se muestra en la terminal y se guarda en `evidencias/`.

## Ejecutar el servidor web

Desde la raíz del proyecto, con el entorno activado y `modelo_final/modelo.keras` generado:

```bash
python server.py --project . --port 8765
```

Abre [http://127.0.0.1:8765](http://127.0.0.1:8765) para subir una imagen. Detén el servidor con `Ctrl+C`. La opción `--project .` es necesaria porque el valor predeterminado de `server.py` apunta a otra carpeta.

**Nota:** `python/ejecutar.py` inicia el entrenamiento y la evaluación, pero requiere `datos/` con el conjunto de imágenes y el manifiesto auditado; esa carpeta no está publicada en este repositorio.
