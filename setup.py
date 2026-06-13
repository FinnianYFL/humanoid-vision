from setuptools import setup
import os
from glob import glob

setup(
    name='vision_control',
    version='0.1.0',
    description='Humanoid Robot Vision Perception Control Module',
    author='Developer',
    author_email='dev@example.com',
    license='MIT',
    packages=[
        'vision_control',
        'vision_control.pipeline',
        'vision_control.ai',
        'vision_control.ros',
        'vision_control.utils',
    ],
    package_dir={'': 'src'},
   data_files=[
       ('share/ament_index/resource_index/packages', ['resource/vision_control']),
       ('share/vision_control', ['package.xml']),
       ('share/vision_control/config', glob('config/*.yaml')),
   ],

    package_data={
        'vision_control': ['ros/msg/*.msg'],
    },
    install_requires=['setuptools'],
    python_requires='>=3.8',
    entry_points={
        'console_scripts': [
            'vision_control_node = vision_control.node:main',
        ],
    },
)
