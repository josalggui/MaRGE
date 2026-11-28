"""Controller for the Tyger reconstruction workflow."""

from importlib import import_module
import sys
import threading

import numpy as np
from PyQt5.QtWidgets import QApplication

from marge.widgets.widget_tyger_recon import TygerTabWidget
import marge.marge_tyger.tyger_config as tyger_conf


_WORKFLOW_MODULES = {
    "LOCAL": "marge.marge_tyger.loc_workflow",
    "WSL": "marge.marge_tyger.wsl_workflow",
    "TEP": "marge.marge_tyger.tep_workflow",
}


def _selected_workflow():
    """Load the workflow selected in the shared Tyger configuration."""
    backend = str(tyger_conf.snraware_version).strip().upper()
    try:
        module_name = _WORKFLOW_MODULES[backend]
    except KeyError as exc:
        choices = ", ".join(_WORKFLOW_MODULES)
        raise RuntimeError(
            f"Tyger backend must be one of {choices}; got {backend or 'None'!r}."
        ) from exc
    return import_module(module_name)


def _batch_size(workflow) -> int:
    """Return the UI override or the selected workflow's default RPK batch size."""
    configured = getattr(tyger_conf, "cp_batchsize_RARE", None)
    if configured is not None:
        return int(configured)
    workflow_config = import_module(f"{workflow.__name__}.config")
    return int(workflow_config.RPK_CP_BATCH_SIZE)


def _display_volume(image) -> np.ndarray:
    """Convert workflow-specific image shapes to one normalized 3-D volume."""
    volume = np.abs(np.asarray(image))
    if volume.ndim == 4 and volume.shape[0] == 1:
        volume = volume[0]
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D Tyger image, got shape {volume.shape}.")
    maximum = np.max(volume)
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("Tyger returned an empty or non-finite image.")
    return volume / maximum * 100


class TygerTabController(TygerTabWidget):

    def __init__(self, *args, **kwargs):
        super(TygerTabController, self).__init__(*args, **kwargs)

        self.rare_run_pk_recon_button.clicked.connect(self.run_rare_pk_recon)
        self.run_snraware_button.clicked.connect(self.run_snraware_recon)
        # self.petra_run_pk_recon_button.clicked.connect(self.run_petra_pk_recon)


    def run_rare_pk_recon(self):

        thread = threading.Thread(target=self.rare_pk_recon)
        thread.start()

    def rare_pk_recon(self):
        if self.main.seq_name == 'RarePyPulseq' or self.main.seq_name == 'RareDoubleImage':
            rawData_path = self.main.file_path
            # print("----- PK Reconstruction Inputs -----")
            if self.rare_method1_radio.isChecked():
                # print("Selected method:", self.rare_method1_radio.text())
                recon_type = 'artpk'
                output_field = 'post_imgTygerARTPK'
            elif self.rare_method2_radio.isChecked():
                # print("Selected method:", self.rare_method2_radio.text())
                recon_type = 'cp'
                output_field = 'post_imgTygerCP'
            # print("K-space type:", self.rare_kspace_combo.currentText())
            # print("B0 file path:", self.rare_recon_text.text())
            boFit_path = self.rare_recon_text.text()
            input_field = getattr(self.main, 'tyger_denoising', None)
            if input_field:
                output_field = output_field + '_den'
            try:
                workflow = _selected_workflow()
                sign_rarepp = [-1, -1, -1, 1, 1, 1, 1, 1, _batch_size(workflow)]
                imgTyger = workflow.reconTygerRARE(
                    rawData_path, recon_type, boFit_path, sign_rarepp,
                    output_field, input_field,
                )
                imageTyger = _display_volume(imgTyger)
                self.main.image_view_widget.main_matrix = imageTyger
                figure = imageTyger
                orientation = self.main.toolbar_image.mat_data['axesOrientation'][0]
                self.main.history_list.addNewItem(stamp="PKrecon",
                                        image=figure,
                                        orientation=orientation,
                                        operation="PKrecon",
                                        space="i",
                                        image_key=self.main.image_view_widget.image_key)
            except Exception as e:
                    print('Tyger reconstruction failed.')
                    print(f'Error: {e}')
        else:
            print('Reconstruction only available for RarePyPulseq and  RareDoubleImage sequences.')
        

    def run_petra_pk_recon(self):

        thread = threading.Thread(target=self.petra_pk_recon)
        thread.start()

    def petra_pk_recon(self):
        if self.main.seq_name == 'PETRA':
            try:
                rawData_path = self.main.file_path
                output_field = 'post_imgTygerART'
                pet_workflow = import_module("marge.marge_tyger.pet_workflow")
                imgTyger = pet_workflow.reconTygerPETRA(rawData_path, output_field)
                imageTyger = _display_volume(imgTyger)
                self.main.image_view_widget.main_matrix = imageTyger
                figure = imageTyger
                orientation=None
                self.main.history_list.addNewItem(stamp="ART",
                                        image=figure,
                                        orientation=orientation,
                                        operation="ART",
                                        space="i",
                                        image_key=self.main.image_view_widget.image_key)
            except Exception as e:
                    print('Tyger reconstruction failed.')
                    print(f'Error: {e}')
        else:
            print('Reconstruction only available for PETRA sequence.')

    def run_snraware_recon(self):

        thread = threading.Thread(target=self.snraware_recon)
        thread.start()

    def snraware_recon(self):
        """
        Run the SNRAware denoising reconstruction in the current thread.

        Selects the appropriate Tyger denoising pipeline (single-echo or
        double-echo TEP) based on the active sequence name, submits the
        job, and updates the image view widget with the denoised result.
        """
        if self.main.seq_name == 'RarePyPulseq' or self.main.seq_name == 'RareDoubleImage':
            rawData_path = self.main.file_path
            out_field = 'post_image3D_den'
            out_field_k = 'post_kSpace3D_den'
            if self.main.seq_name == 'RareDoubleImage':
                try:
                    workflow = _selected_workflow()
                    if not hasattr(workflow, 'denoisingTyger_double'):
                        raise RuntimeError(
                            f"The {tyger_conf.snraware_version!r} Tyger backend "
                            "does not support double-echo denoising."
                        )
                    input_echoes = self.snraware_double.currentText()
                    imgTyger = workflow.denoisingTyger_double(
                        rawData_path, out_field, out_field_k, input_echoes,
                    )
                    imageTyger = _display_volume(imgTyger)
                    if input_echoes == 'even': 
                        self.main.tyger_denoising = out_field_k + '_even'
                    elif input_echoes == 'odd': 
                        self.main.tyger_denoising = out_field_k + '_odd'
                    elif input_echoes == 'all': 
                        self.main.tyger_denoising = out_field_k + '_all'
                    self.main.image_view_widget.main_matrix = imageTyger
                    figure = imageTyger
                    orientation = self.main.toolbar_image.mat_data['axesOrientation'][0]
                    self.main.history_list.addNewItem(stamp="SNRAware",
                                            image=figure,
                                            orientation=orientation,
                                            operation="SNRAware",
                                            space="i",
                                            image_key=self.main.image_view_widget.image_key)
                except Exception as e:
                    print('Tyger reconstruction failed.')
                    print(f'Error: {e}')
            elif self.main.seq_name == 'RarePyPulseq':
                try:
                    workflow = _selected_workflow()
                    imgTyger = workflow.denoisingTyger(
                        rawData_path, out_field, out_field_k,
                    )
                    imageTyger = _display_volume(imgTyger)
                    self.main.tyger_denoising = out_field_k
                    self.main.image_view_widget.main_matrix = imageTyger
                    figure = imageTyger
                    orientation = self.main.toolbar_image.mat_data['axesOrientation'][0]
                    self.main.history_list.addNewItem(stamp="SNRAware",
                                            image=figure,
                                            orientation=orientation,
                                            operation="SNRAware",
                                            space="i",
                                            image_key=self.main.image_view_widget.image_key)
                except Exception as e:
                    print('Tyger reconstruction failed.')
                    print(f'Error: {e}')
        else:
            print('Reconstruction only available for RarePyPulseq and  RareDoubleImage sequences.')


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = TygerTabController(parent=None)
    window.show()
    sys.exit(app.exec_())
