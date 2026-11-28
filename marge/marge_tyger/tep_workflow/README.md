# Flujo TEP aislado

Este paquete contiene el flujo SNRAware TEP completo para adquisiciones RARE
de eco único y doble eco. No importa código ni configuraciones desde la raíz
del repositorio: conversión MAT/MRD, perfil Q, ejecución Tyger, exportación y
YAML pertenecen a esta carpeta.

## Dependencias externas

- Python con `numpy`, `scipy` y `mrd-python==2.2.1`.
- El CLI `tyger` autenticado y accesible desde `PATH`, o Git Bash instalado en
  `C:\Program Files\Git\bin\bash.exe` con `tyger` disponible en ese shell.
- Acceso al backend TEP y a las imágenes indicadas por los YAML de `configs/`.

Instalación de las dependencias Python:

```powershell
python -m pip install -r tep_workflow/requirements.txt
```

## Eco único

```powershell
python -m tep_workflow adquisicion.mat `
  --output-field image3D_den `
  --output-k-field kSpace3D_den
```

## Doble eco

Procesar ambos ecos:

```powershell
python -m tep_workflow adquisicion.mat --echo all
```

También se admiten `--echo odd` y `--echo even`.

## Opciones comunes

- `--exclude-noise N`: excluye una medida de ruido; puede repetirse.
- `--noise-scale X`: fija `--noise.scaling-factor` para esta ejecución
  (predeterminado: `1.25`).
- `--rerun-tyger`: fuerza una nueva ejecución aunque exista una salida vigente.
- `--no-q-correction`: usa el MRD fuente sin la corrección Q.
- `--model 329m`: modelo TEP admitido actualmente.

Los artefactos MRD, perfiles, informes y procedencia se guardan en la carpeta
`mrd` asociada a la adquisición, igual que en el flujo TEP original.

## Barrido de noise scale

Cada valor genera en `mrd` un YAML derivado y una salida MRD independientes.
El YAML base de `configs/` nunca se modifica. La caché comprueba tanto el input
como los hashes de los YAML, por lo que valores distintos no pueden reutilizar
accidentalmente la misma reconstrucción.

En `a_gui.py`, selecciona `TEP (329m)`, introduce el valor y añade cada
combinación a la cola con un identificador de salida diferente.

## Reconstrucción RARE PK

El paquete incluye también la reconstrucción PK autocontenida:

```python
from marge.marge_tyger import tep_workflow

image = tep_workflow.reconTygerRARE(
    raw_data_path,
    "cp",
    bo_fit_path,
    sign,
    output_field,
    input_field,
)
```

La ruta utiliza el CLI Tyger nativo o el disponible mediante Git Bash, igual
que el resto del flujo TEP. Sus conversores MAT/MRD, generación del YAML y
configuración RPK pertenecen a esta carpeta y no importan otros workflows.
