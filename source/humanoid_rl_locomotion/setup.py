"""Installation script for the 'humanoid_rl_locomotion' python package."""

import os
import toml

from setuptools import find_namespace_packages, setup

# Obtain the extension data from the extension.toml file
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
# Read the extension.toml file
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # NOTE: Add dependencies
    "psutil",
]

# Installation operation
setup(
    name="humanoid_rl_locomotion",
    packages=find_namespace_packages(include=["humanoid_rl_locomotion", "humanoid_rl_locomotion.*"]),
    package_data={
        "": ["task.json"],
        "humanoid_rl_locomotion.tasks.vision.agibottech.robots.x2_31dof.motion_reference": [
            "manifest.json",
            "motions.npz",
            "README.md",
        ],
        "humanoid_rl_locomotion.tasks.vision.unitree.robots.g1_29dof.parkour_motion_reference": [
            "parkour_motion_without_run.yaml",
            "parkour_motion_without_run_retargetted.npz",
        ],
    },
    author=EXTENSION_TOML_DATA["package"]["author"],
    maintainer=EXTENSION_TOML_DATA["package"]["maintainer"],
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=INSTALL_REQUIRES,
    license="Apache 2.0",
    include_package_data=True,
    python_requires=">=3.10",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.10",
        "Isaac Sim :: 4.5.0",
    ],
    zip_safe=False,
)
