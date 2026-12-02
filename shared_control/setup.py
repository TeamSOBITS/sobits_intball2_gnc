from glob import glob
from setuptools import find_packages, setup

package_name = 'sobits_intball2_shared_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/maps', glob('maps/*.npy') + glob('maps/*.json')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools', 'numpy', 'scipy'],
    zip_safe=True,
    maintainer='Yoshihisa-Shiiba',
    maintainer_email='yoshihisa.shiiba@gmail.com',
    description='Shared control for Int-Ball2 teleoperation (ESDF, CBF velocity filter).',
    license='BSD-3-Clause',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            # Shared control: limits the approach speed near obstacles.
            'cbf_filter = sobits_intball2_shared_control.cbf_filter.cbf_filter_node:main',
        ],
    },
)
