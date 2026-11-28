# Flujo Local para Ubuntu

`loc_workflow` contiene el flujo autocontenido de denoising SNRAware que se
ejecuta desde Ubuntu y envía el trabajo al backend configurado en el CLI Tyger.
No usa Windows ni `wsl.exe`, y no importa módulos de la raíz del repositorio.

## Modelos

- `small` — 27.7 M parámetros
- `medium` — 55.1 M parámetros
- `large` — 109 M parámetros

Los tres YAML utilizan la imagen
`ghcr.io/mrilab-i3m/snraware_local:v2` y el script
`/app/snraware_pipeline/recon_scripts/stream_recon_RARE.py`, igual que el
flujo local heredado y el flujo WSL.

## Requisitos en Ubuntu

1. Python con las dependencias de `requirements.txt`.
2. El ejecutable `tyger` disponible en `PATH`.
3. El CLI Tyger autenticado y configurado con el endpoint SSH del servidor.

El endpoint no se codifica dentro del paquete. `tyger run exec` utiliza la
configuración activa del CLI, conservando el comportamiento del flujo local
original.

```bash
python3 -m pip install -r loc_workflow/requirements.txt
tyger --version
```

## Single echo

Desde la raíz del repositorio:

```bash
python3 -m loc_workflow adquisicion.mat \
  --model large \
  --noise-scale 0.95 \
  --output-field image3D_den \
  --output-k-field kSpace3D_den
```

También se admiten `--model small` y `--model medium`.

## Double echo

```bash
python3 -m loc_workflow adquisicion_double.mat \
  --echo odd \
  --model large
```

`--echo` admite `odd`, `even` y `all`. Se conserva el comportamiento legado:
la ruta double echo no acepta `--noise-scale` ni `--exclude-noise`.

## Preprocesado tipo 329M (single echo)

Antes de enviar el MRD al modelo, `mat_to_mrd.py` deja la entrada igual que la
prepara el servidor TEP 329M:

1. **Corrección Q** (ver abajo): mismo divisor en señal y ruido.
2. **Filtro gaussiano en k-space**, separable en los tres ejes:
   `h(x) = exp(-s² x² / 2)`, con `x = (i - n/2) / (n/2 - 1)` (±1 en los bordes)
   y `s = KSPACE_FILTER_SIGMA = 1.0`, el mismo que `--kspace-filter.sigma` de
   329M (medido dividiendo espacios k, error < 1e-5). Deja 1 en el centro, 0,61
   en los bordes y 0,37 en las esquinas. Con `0` se desactiva.
3. **Sigma real del ruido** de la imagen filtrada que ve el modelo:
   `sigma = std(data_noise)/√2 · √(Σ h² en muestras adquiridas) / N`
   (solo las muestras adquiridas llevan ruido, de ahí el factor √pF con
   partial Fourier), multiplicada por `SNRAWARE_SIGMA_FACTOR = 0.95`.
   Se escribe el `noise_std` que hace que el contenedor use exactamente esa sigma.

Los dos valores están en `config.py`. `--noise-scale` / `noise_scale` es ese
factor sobre la sigma real (1.0 = ruido medido; menos = más grano, más = más
suave). Validado con ACR 741 y rodilla T1/STIR frente a 329M.

## Corrección Q

La corrección Q está activada por defecto. El paquete genera o reutiliza un
perfil verificado y aplica el mismo divisor a señal y ruido antes de crear el
MRD enviado a Tyger. Puede desactivarse con `--no-q-correction`.

## API Python

```python
from loc_workflow import denoisingTyger

image = denoisingTyger(
    "adquisicion.mat",
    "image3D_den",
    "kSpace3D_den",
    model="large",
    noise_scale=0.95,  # por defecto config.SNRAWARE_SIGMA_FACTOR
    q_correction=True,
)
```

El flujo mantiene el transporte original por `stdin`/`stdout`:

1. MAT → MRD en memoria.
2. `tyger run exec -f <yaml>`.
3. MRD → campos de imagen y k-space en el MAT original.

## Reconstrucción RARE PK

El paquete incluye también la reconstrucción PK autocontenida para Ubuntu:

```python
from marge.marge_tyger import loc_workflow

image = loc_workflow.reconTygerRARE(
    raw_data_path,
    "cp",
    bo_fit_path,
    sign,
    output_field,
    input_field,
)
```

La ruta ejecuta `tyger run exec` localmente y transporta el MRD por
`stdin`/`stdout`. Sus conversores MAT/MRD, generación del YAML y configuración
RPK pertenecen a esta carpeta y no importan otros workflows.
