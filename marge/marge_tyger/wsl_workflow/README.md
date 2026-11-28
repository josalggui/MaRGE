# Flujo WSL

Este directorio contiene el flujo Windows/WSL completo del denoising SNRAware.
No importa código ni lee configuraciones de la raíz del repositorio. Se puede
copiar como una unidad, siempre que estén instaladas sus dependencias Python.

## Responsabilidades

- Windows lee el MAT, prepara la corrección Q y convierte MAT → MRD.
- `wsl.exe` ejecuta exclusivamente `tyger run exec` dentro de Linux.
- El MRD viaja por `stdin`/`stdout`; no se copia la adquisición a WSL.
- Windows convierte el MRD de salida y actualiza el MAT.

El paquete incluye sus conversores MAT/MRD, ajuste del perfil Q, modelo de
ruido, selección de modelos y los tres YAML de Tyger.

## Dependencias externas

Solo son externas las dependencias instalables y el entorno de ejecución:

- Python con `numpy`, `scipy` y `mrd-python==2.2.1`.
- Windows con WSL2.
- `tyger` instalado y configurado dentro de la distribución WSL elegida.
- Docker/GPU accesibles para el Tyger local.

Las dependencias Python pueden instalarse desde el propio directorio:

```powershell
python -m pip install -r wsl_workflow/requirements.txt
```

## Ejecución

Desde la raíz del repositorio:

```powershell
python -m wsl_workflow adquisicion.mat --model small
```

Opciones WSL explícitas:

```powershell
python -m wsl_workflow adquisicion.mat `
  --distro Ubuntu-24.04 `
  --tyger tyger `
  --model medium
```

También se admiten `MARGE_WSL_DISTRO`, `MARGE_WSL_TYGER` y
`MARGE_WSL_DENOISING_YML`. Los argumentos de línea de órdenes tienen prioridad.

`MARGE_WSL_DENOISING_YML` y `--yml` deben contener una ruta visible desde WSL.
Al usar un YAML personalizado, el modelo queda definido por ese fichero y debe
mantenerse `--model large`.

## Preprocesado tipo 329M (single echo)

Antes de enviar el MRD al modelo, `mat_to_mrd.py` deja la entrada igual que la
prepara el servidor TEP 329M:

1. **Corrección Q** (en Windows): mismo divisor en señal y ruido.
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

Mantener `config.py` igual que en `loc_workflow` (el paquete es autocontenido).

## Reconstrucción RARE PK

El paquete también incluye una ruta PK autocontenida. La conversión MAT/MRD se
ejecuta en Windows y el MRD se envía por `stdin` al CLI Tyger instalado en WSL:

```python
from marge.marge_tyger import wsl_workflow

image = wsl_workflow.reconTygerRARE(
    raw_data_path,
    "cp",
    bo_fit_path,
    sign,
    output_field,
    input_field,
)
```

`rpk_mat_to_mrd.py`, `rpk_mrd_to_mat.py`, la generación del YAML y la
configuración de la imagen Docker pertenecen a esta carpeta; la ruta PK no
importa componentes de otros workflows.

## Compatibilidad

`tyger_denoising_wsl.py` en la raíz es una fachada temporal. Las integraciones
existentes pueden seguir importando `tyger_denoising_wsl.denoisingTyger`; el
código nuevo debe importar `wsl_workflow` o usar la entrada CLI anterior.
