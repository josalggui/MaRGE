# PETRA workflow

Paquete autocontenido para la reconstrucción PETRA mediante Tyger. Incluye la
ejecución, la conversión MAT a MRD, la exportación MRD a MAT y el YAML del
reconstructor.

## API Python

```python
from marge.marge_tyger import pet_workflow

image = pet_workflow.reconTygerPETRA(raw_data_path, output_field)
```

Dependencias externas: `numpy`, `scipy`, `mrd-python`, el CLI `tyger` y
acceso a la imagen indicada por `petra_art.yml`.

