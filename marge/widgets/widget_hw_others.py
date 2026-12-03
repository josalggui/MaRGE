"""Widget for miscellaneous hardware configuration parameters."""

import sys
import csv
from marge.configs import hw_config as hw
import marge.marge_tyger.tyger_config as tyger_conf
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLineEdit, QPushButton,
    QHBoxLayout, QLabel, QGridLayout
)

class OthersWidget(QWidget):
    def __init__(self):
        super().__init__()

        # Main layout
        self.main_layout = QVBoxLayout()
        self.layout = QGridLayout()
        self.main_layout.addLayout(self.layout)

        # Parameters to save inputs
        self.labels = []
        self.values = []
        self.tips = []

        # Add inputs
        self.add_input(label="Scanner name", value="Physio I", tip="Name of the MRI scanner")
        self.add_input(label="Institution name", value="MRILab - I3M", tip="Name of the institution that owns the scanner")
        self.add_input(label="Manufacturer", value="MRILab - I3M", tip="Name of the company that fabricated the scanner")
        self.add_input(label="FOVx (cm)", value="20.0", tip="Field of View in the X direction")
        self.add_input(label="FOVy (cm)", value="20.0", tip="Field of View in the Y direction")
        self.add_input(label="FOVz (cm)", value="20.0", tip="Field of View in the Z direction")
        self.add_input(label="Shimming factor", value="1e-5", tip="Factor used for shimming adjustments")
        self.add_input(label="Bash path", value="gnome-terminal", tip="Path for executing bash commands")
        self.add_input(label="Tyger server", value="localhost", tip="Tyger server")
        self.add_input(label="Tyger batch size", value="1000", tip="Tyger batch size. Reduce the value for weaker GPUs")
        self.add_input(label="SNRAware version", value="None", tip="'None', 'Local', 'TEP'")
        self.add_input(label="Docker for distortion correction", value="None", tip="Docker image path for tyger reconstruction")
        self.add_input(label="Arduino autotuning", value="242353133363518050E0",
                       tip="Arduino serial number for autotuning")
        self.add_input(label="Arduino autotuning baudrate", value="115200", tip="Arduino baudrate for autotuning")
        self.add_input(label="Arduino interlock", value="242353133363518050E1",
                       tip="Arduino serial number for interlock system")
        self.add_input(label="Arduino interlock baudrate", value="115200", tip="Arduino baudrate for interlock")
        self.add_input(label="Arduino SDRO", value="44238313139351507280",
                       tip="Arduino serial number for SDRO")
        self.add_input(label="Arduino SDRO baudrate", value="115200", tip="Arduino baudrate for SDRO")

        # Dictionary to store references to input fields
        self.input_boxes = {}

        # Create blocks iteratively
        for row, (label, value) in enumerate(zip(self.labels, self.values)):
            label_widget = QLabel(label)
            input_box = QLineEdit(value)
            input_box.setStatusTip(self.tips[row])
            self.input_boxes[label] = input_box

            self.layout.addWidget(label_widget, row, 0)  # Label in column 0
            self.layout.addWidget(input_box, row, 1)  # Input box in column 1

        # Buttons
        self.save_button = QPushButton('Save', self)
        self.save_button.clicked.connect(self.save_others_entries)

        layout = QHBoxLayout()
        layout.addWidget(self.save_button)
        self.main_layout.addLayout(layout)
        self.main_layout.addStretch()

        self.setLayout(self.main_layout)
        self.setWindowTitle('Others Entry')
        self.resize(400, 200)

        # Load saved gradient entries
        self.load_others_entries()

        # Update hardware
        self.update_hw_config_others()

    def add_input(self, label="", value="", tip=""):
        self.labels.append(label)
        self.values.append(value)
        self.tips.append(tip)

    def update_hw_config_others(self):
        hw.fov = [float(self.input_boxes["FOVx (cm)"].text()),
                  float(self.input_boxes["FOVy (cm)"].text()),
                  float(self.input_boxes["FOVz (cm)"].text())]
        hw.shimming_factor = float(self.input_boxes["Shimming factor"].text())
        hw.bash_path = self.input_boxes["Bash path"].text()
        hw.ard_sn_interlock = self.input_boxes["Arduino interlock"].text()
        hw.ard_br_interlock = int(self.input_boxes["Arduino interlock baudrate"].text())
        hw.ard_sn_autotuning = self.input_boxes["Arduino autotuning"].text()
        hw.ard_br_autotuning = int(self.input_boxes["Arduino autotuning baudrate"].text())
        hw.ard_sn_sdro = self.input_boxes["Arduino SDRO"].text()
        hw.ard_br_sdro = int(self.input_boxes["Arduino SDRO baudrate"].text())
        tyger_conf.tyger_server = self.input_boxes["Tyger server"].text()
        tyger_conf.cp_batchsize_RARE = int(self.input_boxes["Tyger batch size"].text())
        tyger_conf.docker_img_RARE = self.input_boxes["Docker for distortion correction"].text()
        tyger_conf.snraware_version = self.input_boxes["SNRAware version"].text()

    def save_others_entries(self):
        """Save the current 'Others' hardware configuration entries to configs/hw_others.csv."""
        file_name = "configs/hw_others.csv"
        with open(file_name, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["ID", "Value"])
            for label, input_box in self.input_boxes.items():
                writer.writerow([label, input_box.text()])  # Write each pair
        self.update_hw_config_others()
        print(f"Data saved for others.")

    def load_others_entries(self):
        """Load label-value pairs from a CSV file and update the input fields."""
        file_path = "configs/hw_others.csv"
        try:
            with open(file_path, mode="r", newline="") as file:
                reader = csv.reader(file)
                next(reader)  # Skip header row

                for row in reader:
                    if len(row) == 2:  # Ensure row has two columns
                        label, value = row
                        if label in self.input_boxes:
                            self.input_boxes[label].setText(value)  # Update input box
        except:
            print("No hardware configuration loaded for others hardware.")


if __name__ == '__main__':
    # Run the application
    app = QApplication(sys.argv)
    widget = OthersWidget()
    widget.show()
    sys.exit(app.exec())